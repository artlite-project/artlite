"""A device's configuration (``array.config``, no NPU): the registers of the DMAs' BDs and the order of the writes."""

import itertools
import struct
from collections.abc import Callable

import numpy as np
import pytest

from artlite.array import config, ops
from artlite.array import model as M

CORE, MEM = (1, 2), (1, 1)
I32 = M.MemType((1 << 20,), "i32")


def words(tile: M.Tile, bd: M.Bd, *, next_id: int | None = None, owner: M.Tile | None = None) -> list[int]:
    """The registers of a BD of ``tile``, its buffer ``b`` and lock ``l`` on ``owner``."""
    owner = owner or tile
    return config.bd_words(tile, bd, next_id=next_id, buffers={"b": M.Buffer("b", owner, I32, address=0x400)},
                           locks={"l": M.Lock("l", owner, 0, 5)})


@pytest.mark.parametrize(("column", "base", "lock"), [(-1, 0, 5), (0, 0x80000, 69), (1, 0x100000, 133)])
def test_memtile_bd(column: int, base: int, lock: int) -> None:
    """A memory tile's BD reaches its west and east neighbours' memory and locks: the address and lock ids by column.
    "Greater or equal" is a negated value."""
    bd = M.Bd("b", 8, 64, acquire=("l", 1, True), release=("l", 2), packet=(1, 3))
    w = words(MEM, bd, next_id=30, owner=(MEM[0] + column, 1))
    assert w[0] == 1 << 31 | 1 << 28 | 3 << 23 | 64
    assert w[1] == 30 << 20 | 1 << 19 | (base + 0x400 + 32) >> 2
    assert w[7] == 1 << 31 | 2 << 24 | lock << 16 | 1 << 15 | 0x7F << 8 | lock


def test_core_bd() -> None:
    w = words(CORE, M.Bd("b", 8, 64, release=("l", 1)), next_id=None)
    assert w[0] == (0x420 >> 2) << 14 | 64
    # (a BD with one lock names it in both fields, the other with value 0 and no acquire)
    assert w[5] == 1 << 25 | 1 << 18 | 5 << 13 | 5
    assert words(CORE, M.Bd("b", 0, 8, acquire=("l", 1, False)))[5] >> 5 & 0xFF == 0x80 | 1


def bd(*, length: int = 8, walk: list[tuple[int, int]] | None = None, pad: list[tuple[int, int]] | None = None,
       iteration: tuple[int, int, int] | None = None, value: int = 1) -> M.Bd:
    return M.Bd("b", 0, length, walk, pad, acquire=("l", value, True), iteration=iteration)


FIELDS = [  # (tile, field, the BD with the field at n, the largest n that fits)
    (MEM, "steps", lambda n: bd(walk=[(2, n), (4, 1)]), 1 << 17),
    (MEM, "sizes", lambda n: bd(walk=[(n, 8), (8, 1)]), 1023),
    (MEM, "iterations", lambda n: bd(iteration=(n, 8, 0)), 64),
    (MEM, "steps", lambda n: bd(iteration=(2, n, 0)), 1 << 17),
    (MEM, "length", lambda n: bd(length=n), (1 << 17) - 1),
    (MEM, "padding", lambda n: bd(walk=[(8, 1)], pad=[(n, 0)]), 63),
    (MEM, "padding", lambda n: bd(walk=[(2, 8), (8, 1)], pad=[(0, n), (0, 0)]), 31),
    (MEM, "padding", lambda n: bd(walk=[(2, 64), (2, 8), (8, 1)], pad=[(n, 0), (0, 0), (0, 0)]), 15),
    (MEM, "lock values", lambda n: bd(value=n), 63),
    (CORE, "steps", lambda n: bd(walk=[(2, n), (4, 1)]), 1 << 13),
    (CORE, "sizes", lambda n: bd(walk=[(n, 8), (8, 1)]), 255),
    (CORE, "length", lambda n: bd(length=n), (1 << 14) - 1),
]


@pytest.mark.parametrize(("tile", "what", "make", "most"), FIELDS)
def test_bd_field_range(tile: M.Tile, what: str, make: Callable[[int], M.Bd], most: int) -> None:
    """The largest value of a field encodes, one more raises (and does not spill into the next field)."""
    assert words(tile, make(most))
    with pytest.raises(NotImplementedError, match=f"with {what} "):
        words(tile, make(most + 1))


@pytest.mark.parametrize(("tile", "walk", "owner", "message"), [
    (CORE, None, (2, 2), "reaching tile"),
    (MEM, None, (3, 1), "reaching tile"),
    (MEM, None, (1, 2), "reaching tile"),
    (CORE, [(2, 8)] * 4, None, "walk of 4 dimensions"),
])
def test_bd_unreachable(tile: M.Tile, walk: list[tuple[int, int]] | None, owner: M.Tile | None, message: str) -> None:
    with pytest.raises(NotImplementedError, match=message):
        words(tile, bd(walk=walk), owner=owner)


def test_bd_refuses() -> None:
    i8 = {"b": M.Buffer("b", MEM, M.MemType((64,), "i8"), address=0)}
    for bad in (M.Bd("b", 0, 6), M.Bd("b", 2, 4)):
        with pytest.raises(ValueError, match="not whole words"):
            config.bd_words(MEM, bad, next_id=None, buffers=i8, locks={})
    with pytest.raises(NotImplementedError, match="padding in a core tile"):
        words(CORE, bd(walk=[(8, 1)], pad=[(1, 0)]))


@pytest.mark.parametrize("walk", [
    pytest.param([(2, 8), (6, 1)], id="inner-size-of-6-bytes"),
    pytest.param([(2, 6), (8, 1)], id="outer-stride-of-6-bytes"),
    pytest.param([(2, 0), (8, 1)], id="stride-0"),
])
def test_bd_inexpressible_walk(walk: list[tuple[int, int]]) -> None:
    """A walk that word-granular registers cannot hold raises."""
    buffers = {"b": M.Buffer("b", MEM, M.MemType((64,), "i8"), address=0)}
    with pytest.raises((ValueError, NotImplementedError), match="walk|word|step"):
        config.bd_words(MEM, M.Bd("b", 0, walk[0][0] * walk[1][0], walk), next_id=None, buffers=buffers, locks={})


def test_bd_pad_of_a_fourth_dimension() -> None:
    walk, pad = [(2, 256), (2, 64), (2, 8), (8, 1)], [(1, 0), (0, 0), (0, 0), (0, 0)]
    with pytest.raises(NotImplementedError, match="pad"):
        words(MEM, bd(length=96, walk=walk, pad=pad))


# --- a device ---------------------------------------------------------------------------------------------------------


def core_elf(segments: list[tuple[int, bytes, int]]) -> bytes:
    """A 32-bit ELF with the load segments (address, file bytes, bytes in memory)."""
    at = 52 + 32 * len(segments)
    headers, data = b"", b""
    for address, content, size in segments:
        headers += struct.pack("<8I", 1, at + len(data), address, address, len(content), size, 5, 4)
        data += content
    head = struct.pack("<6s22xI10xHH6x", b"\x7fELF\x01\x01", 52, 32, len(segments))
    return head + headers + data


def small_device() -> tuple[M.Device, dict[M.Tile, bytes]]:
    """A core with a program and data, a memory tile with a chain of two BDs, a lock on each."""
    bds = [M.Bd("m", 0, 8, acquire=("go", 1, True), next=1, id=0), M.Bd("m", 8, 8, release=("go", 1), next=0, id=1)]
    device = M.Device(
        "main", tiles=[MEM, CORE], cores=[M.Core(CORE, [])],
        buffers=[M.Buffer("m", MEM, M.MemType((16,), "i32"), address=0),
                 M.Buffer("t", CORE, M.MemType((6,), "i8"), address=0x800, init=-1)],
        locks=[M.Lock("go", MEM, 2, 0), M.Lock("own", CORE, 1, 0)],
        chains=[M.Chain(MEM, "MM2S", 0, bds, 3)],
        switchboxes=[M.Switchbox(MEM, False, [("DMA", 0, "North", 0)])])
    elf = core_elf([(0, bytes(range(32)), 32), (0x70400, b"\x01\x02\x03\x04\x05", 12)])
    return device, {CORE: elf}


def writes(out: list[ops.Op]) -> list[tuple[int, int, int | None]]:
    """(address, value, mask or None: the whole word) of every word written, in order."""
    got: list[tuple[int, int, int | None]] = []
    for op in out:
        if isinstance(op, ops.Block):
            got += [(op.address + 4 * i, int(w), None) for i, w in enumerate(op.words)]
        else:
            got.append((op.address, op.value, op.mask or None if isinstance(op, ops.Mask) else None))
    return got


def test_configure_order() -> None:
    """A core is off while its program loads and enabled at the very end; its locks are zeroed before the initial
    values; a channel's BDs are written before its first is queued."""
    device, elfs = small_device()
    got = writes(config.configure(device, elfs))

    def at(address: int, tile: M.Tile, *, value: int | None = None, mask: int | None = None) -> int:
        full = ops.address(*tile, address)
        return next(i for i, w in enumerate(got) if w[0] == full and (value is None or w[1:] == (value, mask)))

    control, program, locks = 0x32000, 0x20000, 0x1F000
    assert at(control, CORE, value=0, mask=1) < at(program, CORE) < at(control, CORE, value=1, mask=1)
    assert got[-1] == (ops.address(*CORE, control), 1, 1)
    assert at(locks, CORE, value=0) < at(locks, CORE, value=1)
    queue = at(0xA0634, MEM, value=3 << 16)  # (MM2S 0 of the memory tile: BD 0, repeat 3)
    assert max(at(0xA0000, MEM), at(0xA0020, MEM)) < queue < at(0xA0630, MEM, value=1)


def test_configure_memory() -> None:
    """A program segment goes to the program memory, a data segment to the core's own memory with its tail zeroed, a
    buffer's initial values likewise; bytes past the last whole word are a masked write."""
    device, elfs = small_device()
    got = {address: (value, mask) for address, value, mask in writes(config.configure(device, elfs))}

    def core(offset: int) -> tuple[int, int | None]:
        return got[ops.address(*CORE, offset)]

    assert core(0x20000) == (0x03020100, None) and core(0x2001C) == (0x1F1E1D1C, None)
    assert [core(0x400 + 4 * i)[0] for i in range(3)] == [0x04030201, 5, 0]
    assert core(0x800) == (0xFFFFFFFF, None) and core(0x804) == (0xFFFF, 0xFFFF)


def test_expanded_writes_the_same() -> None:
    """The library's form writes the same words in the same order: only the grouping and no-mask masks differ."""
    device, elfs = small_device()
    plain, expanded = config.configure(device, elfs), config.expanded(device, elfs)
    assert writes(expanded) == writes(plain)
    assert not any(isinstance(op, ops.Mask) and op.mask == 0 for op in expanded)
    blocks = [(a, b) for a, b in itertools.pairwise(expanded) if isinstance(a, ops.Block) and isinstance(b, ops.Block)]
    assert all(a.address + 4 * len(a.words) != b.address for a, b in blocks)
    assert sum(isinstance(op, ops.Block) for op in expanded) < sum(isinstance(op, ops.Block) for op in plain)
    assert all(np.asarray(op.words).dtype == np.uint32 for op in expanded if isinstance(op, ops.Block))


@pytest.mark.parametrize(("elfs", "error", "message"), [
    ({(2, 2): b""}, ValueError, "without a core"),
    ({CORE: b"\x7fELF\x02\x01" + bytes(60)}, NotImplementedError, "32-bit"),
    ({CORE: core_elf([(0x4000, bytes(4), 4)])}, NotImplementedError, "neither the program nor"),
])
def test_configure_refuses(elfs: dict[M.Tile, bytes], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        config.configure(small_device()[0], elfs)

"""``array.alloc``: addresses and banks of the tiles' buffers, what the kernels' static data takes (checked against
Peano's lld) and the ranges of a core's linker script (host only)."""

from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from artlite.array import alloc, link
from artlite.array import model as M
from artlite.elf_parser import parse_elf
from artlite.operators import toolchain

CORE, MEM = (0, 2), (0, 1)
BANK = 0x4000
NO_DATA = alloc.StaticData((0, 1), ((0, 1),) * 4)


def buf(name: str, size: int, tile: M.Tile = CORE, **kw: Any) -> M.Buffer:
    return M.Buffer(name, tile, M.MemType((size,), "i8"), **kw)


def device(*buffers: M.Buffer, stack: int | None = 1024) -> M.Device:
    """A device of the buffers, with a core on CORE (``stack`` None: without)."""
    cores = [] if stack is None else [M.Core(CORE, [], stack)]
    return M.Device("main", buffers=list(buffers), cores=cores)


def assigned(d: M.Device, static: alloc.StaticData = NO_DATA) -> dict[str, tuple[int, int]]:
    """{buffer: (start, end)} after ``alloc.assign``."""
    alloc.assign(d, {c.tile: static for c in d.cores})
    return {b.name: (b.address, b.address + b.type.nbytes) for b in d.buffers if b.address is not None}


def disjoint(ranges: list[tuple[int, int]]) -> bool:
    return all(a[1] <= b[0] for a, b in pairwise(sorted(ranges)))


@pytest.mark.parametrize("stack", [1024, 4096])
def test_core_tile_layout(stack: int) -> None:
    """Buffers overlap neither each other nor the stack at the memory's start, and lie in the bank they say."""
    sizes = [16000, 16000, 12000, 8192, 4000, 256, 63, 8, 4]
    d = device(*(buf(f"b{i}", n) for i, n in enumerate(sizes)), stack=stack)
    at = assigned(d)
    assert len(at) == len(sizes) and disjoint([(0, stack), *at.values()])
    assert max(end for _, end in at.values()) <= alloc.CORE_MEMORY
    for b in d.buffers:
        assert b.address is not None and b.bank == b.address // BANK
        assert b.address % (64 if b.type.nbytes >= 64 else 32) == 0


def test_memory_tile_layout() -> None:
    d = device(*(buf(f"b{i}", 60_000, MEM) for i in range(8)), buf("small", 6, MEM), stack=None)
    at = assigned(d)
    assert disjoint(list(at.values())) and max(end for _, end in at.values()) <= alloc.MEM_MEMORY
    assert all(start % 4 == 0 for start, _ in at.values())


def test_initialized_buffer_keeps_off_the_first_word_of_column_0() -> None:
    d = device(buf("lut", 64, MEM, init=7), stack=None)
    assert assigned(d)["lut"][0] >= 4


def test_pinned_addresses_and_banks_are_kept() -> None:
    d = device(buf("free", 16000), buf("at", 100, address=0x8000), buf("in3", 100, bank=3), buf("in0", 100, bank=0),
               buf("big", 16000))
    at = assigned(d)
    assert at["at"][0] == 0x8000 and disjoint([(0, 1024), *at.values()])
    assert {b.name: b.bank for b in d.buffers if b.name in ("at", "in3", "in0")} == {"at": 2, "in3": 3, "in0": 0}
    assert at["in3"][0] // BANK == 3 and at["in0"][0] // BANK == 0


@pytest.mark.parametrize(("buffers", "error", "match"), [
    ([buf("a", 64, address=0x2000), buf("b", 64, address=0x2020)], ValueError, "b: 64 bytes at 0x2020 .* not free"),
    ([buf("a", 64, address=0x200)], ValueError, "not free"),  # (in the stack)
    ([buf("a", 64, address=0xFFE0)], ValueError, "not free"),  # (past the memory)
    ([buf("a", 64, address=0x2004)], ValueError, "not aligned"),
    ([buf("a", 64, address=0x2000, bank=1)], ValueError, "is not in bank 1"),
    ([buf("a", 64, bank=4)], ValueError, "there is no bank 4"),
    ([buf("a", 20000, bank=1)], NotImplementedError, r"tile \(0, 2\): no layout found"),
    ([buf("a", 40000), buf("b", 30000)], NotImplementedError, "2 buffers \\(70000 bytes, stack 1024"),
    ([buf("a", 0x80000 + 4, MEM)], NotImplementedError, r"tile \(0, 1\): no layout found"),
    ([buf("a", 64, (0, 0))], NotImplementedError, "shim tile"),
])
def test_refused(buffers: list[M.Buffer], error: type[Exception], match: str) -> None:
    d = device(*(M.Buffer(b.name, b.tile, b.type, b.address, b.bank) for b in buffers))
    with pytest.raises(error, match=match):
        assigned(d)
    assert [b.address for b in d.buffers] == [b.address for b in buffers]  # (none moved)


def test_static_data_is_reserved_once() -> None:
    static = alloc.StaticData((200, 64), ((0, 1), (96, 32), (0, 1), (0, 1)))
    d = device(buf("a", 4096))
    at = assigned(d, static)
    reserved = {b.name: (b.kind, b.type.nbytes, b.bank) for b in d.buffers if b.kind}
    assert reserved["core_data_0_2"][:2] == ("core_data", 200)
    assert reserved["bank_reserved_0_2_1"] == ("bank_reserved", 96, 1) and len(reserved) == 2
    assert disjoint([(0, 1024), *at.values()])

    region = alloc.data_region(d, CORE)
    assert region.reserved and region.stack == (0, 1024)
    assert region.data == (at["core_data_0_2"][0], 200) and region.banks[1] == (at["bank_reserved_0_2_1"][0], 96)
    for bank in (0, 2, 3):  # (the free rest of the other banks, where a library's data may go)
        start, length = region.banks[bank]
        assert bank * BANK <= start and start + length <= (bank + 1) * BANK
        assert disjoint([(0, 1024), at["a"], at["core_data_0_2"], (start, start + length)])
    with pytest.raises(ValueError, match="already has a buffer core_data_0_2"):
        assigned(d, static)


def test_data_region_without_static_data() -> None:
    """The data region is then the largest free run; the script starts it behind a bank's sections inside it."""
    d = device(buf("a", 0x100, address=0x2000))
    assigned(d)
    region = alloc.data_region(d, CORE)
    assert not region.reserved and region.data == (0x2100, 0x10000 - 0x2100)
    assert region.banks[0] == (0x2100, BANK - 0x2100) and region.banks[2] == (2 * BANK, BANK)
    text = region.memory()
    assert "data (!RX) : ORIGIN = MAX(" in text and "SIZEOF(.aie.bank1)" in text
    assert "SIZEOF(.aie.bank0)" in text and f"ORIGIN = 0x{0x70000 + 2 * BANK:X}" in text


@pytest.mark.parametrize(("d", "tile", "match"), [
    (device(), (0, 3), "has no core"),
    (device(buf("a", 4)), CORE, "buffer a has no address"),
])
def test_data_region_refused(d: M.Device, tile: M.Tile, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        alloc.data_region(d, tile)


KERNELS = """
typedef int int32;
alignas(32) const int32 table[24] = {1, 2, 3};
alignas(32) const int32 other_table[512] = {1};
const char *const names[2] = {"one", "three"};
int32 scratch[10];
__attribute__((section(".aie.bank2"))) alignas(32) int32 pinned[20] = {1};
extern "C" void used(int32 *out, int32 i) {
  out[0] = table[i] + pinned[i] + names[i][0];
  scratch[i] = out[0];
}
extern "C" void other(int32 *out, int32 i) { out[0] = other_table[i]; }
"""


def test_static_data_is_what_lld_keeps(tmp_path: Path) -> None:
    """The sizes read from the kernels' object are those of the sections lld links for a core that calls ``used``."""
    clang, path = toolchain.clangpp(), str(tmp_path)
    (tmp_path / "kernel.cc").write_text(KERNELS)
    toolchain.run([clang, "-c", "-O2", "-std=c++20", "-ffunction-sections", "-fdata-sections",
                   f"--target={toolchain.AIE_TARGET}", "kernel.cc", "-o", link.KERNEL_OBJECT], cwd=path)
    object_bytes = (tmp_path / link.KERNEL_OBJECT).read_bytes()
    static = alloc.static_data(object_bytes, {"u": {"used"}, "o": {"other"}, "b": {"used", "other"}})
    assert static["o"] == alloc.StaticData((2048, 32), ((0, 1),) * 4)
    assert static["b"].data[0] >= static["u"].data[0] + 2048

    (tmp_path / link.CORE_SOURCE).write_text(
        'extern "C" { void used(int *, int); extern int b0[]; void core_0_2() { used(b0, 1); } }\n')
    link.compile_cores(path, clang=clang, run=toolchain.run)
    region = alloc.DataRegion((0, 1024), (0x1000, 0x1000), tuple((b * BANK + 0x400, 0x1000) for b in range(4)), True)
    script = link.script(region, symbols={"b0": (0x70400, 64)}, turns={}, kernels=True, main="core_0_2")
    (elf,) = link.link_all({"p": script}, path=path, clang=clang, run=toolchain.run).values()
    sections = {s.name: s for s in parse_elf(elf).sections}
    data, bss, bank = sections[".data"], sections[".bss"], sections[".aie.bank2"]
    assert static["u"].data[0] == bss.addr + bss.size - data.addr
    assert static["u"].banks[2][0] == bank.size == 80
    assert [static["u"].banks[b][0] for b in (0, 1, 3)] == [0, 0, 0]

    with pytest.raises(KeyError, match="does not define 'missing'"):
        alloc.static_data(object_bytes, {"u": {"missing"}})

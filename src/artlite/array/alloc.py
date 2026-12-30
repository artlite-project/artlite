"""Where a design's buffers live: addresses and banks of every tile's data memory, and what a core's kernels need of
it for their static data.

``static_data`` reads the kernels' relocatable object once and, per set of functions a core calls, walks what
``lld --gc-sections`` keeps of it and lays the kept data sections out as the cores' linker script does (``.data*`` then
``.rodata*``, then ``.bss*``, and one output section per bank). It stands in for a link of every core before placement:
the cores' own objects and the libraries hold no data, so the kernels' object decides the sizes.

``assign`` places the buffers of a device: per tile, pinned buffers first, then the others, bank-pinned before the rest
and large before small, each at the best-ranked free address (``_candidates``), undoing a choice that leaves a later
buffer no room.

``data_region`` gives the ranges a core's linker script grants its stack and its static data.

Units: bytes, addresses relative to the tile's data memory.
"""

from __future__ import annotations

import struct
from bisect import insort
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .model import Buffer, Device, MemType, Tile

CORE_MEMORY = 0x10000  # a core tile's data memory
CORE_BANKS = 4
MEM_MEMORY = 0x80000  # a memory tile's
MEM_BANKS = 8
CORE_BASE = 0x70000  # where a core sees its own data memory
PROGRAM_MEMORY = 0x4000
BUS_ALIGN = 32  # a core's load / store bus
VECTOR_ALIGN = 64  # a full-width vector access; a buffer large enough to hold one gets this
MEM_ALIGN = 4  # a memory tile's (DMA only)
BUDGET = 100_000  # placements the search tries per tile


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# --- the kernels' static data -----------------------------------------------------------------------------------------

SHT_SYMTAB, SHT_RELA, SHT_NOTE, SHT_REL, SHT_INIT_ARRAY, SHT_FINI_ARRAY, SHT_PREINIT_ARRAY, SHT_GROUP = (
    2, 4, 7, 9, 14, 15, 16, 17)
SHF_ALLOC, SHF_EXECINSTR, SHF_MERGE, SHF_STRINGS, SHF_LINK_ORDER, SHF_RETAIN = 0x2, 0x4, 0x10, 0x20, 0x80, 0x200000
SHN_UNDEF, SHN_LORESERVE, SHN_COMMON = 0, 0xFF00, 0xFFF2
_SYMBOL = np.dtype([("name", "<u4"), ("value", "<u4"), ("size", "<u4"), ("info", "u1"), ("other", "u1"),
                    ("shndx", "<u2")])
_RELA = np.dtype([("offset", "<u4"), ("info", "<u4"), ("addend", "<i4")])


# sections merged into one: (input description, name, flags, entry size, alignment)
type _Merged = tuple[int, str, int, int, int]


class StaticData(NamedTuple):
    """What a core's kernels keep in its data memory, as (bytes, alignment)."""

    data: tuple[int, int]  # the unpinned ``.data``, ``.rodata`` and ``.bss``
    banks: tuple[tuple[int, int], ...]  # what is pinned to each bank


@dataclass(slots=True)
class _Section:
    name: str
    type: int
    flags: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    entsize: int


class _Object:
    """A relocatable ELF32 object: its sections, its global definitions and what each section refers to."""

    def __init__(self, data: bytes) -> None:
        if data[:6] != b"\x7fELF\x01\x01" or struct.unpack_from("<H", data, 16)[0] != 1:
            raise NotImplementedError("not a little-endian relocatable ELF32 object")
        shoff = struct.unpack_from("<I", data, 32)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<3H", data, 46)
        if shentsize != 40 or not shnum or shstrndx >= SHN_LORESERVE:
            raise NotImplementedError("ELF with extended section numbering")
        raw = [struct.unpack_from("<10I", data, shoff + 40 * i) for i in range(shnum)]
        names = data[raw[shstrndx][4]:raw[shstrndx][4] + raw[shstrndx][5]]

        def text(table: bytes, at: int) -> str:
            return table[at:table.index(b"\0", at)].decode()

        self.data = data
        self.sections = [_Section(text(names, n), t, f, off, size, link, info, max(al, 1), es)
                         for n, t, f, _, off, size, link, info, al, es in raw]
        if any(s.type == SHT_REL for s in self.sections):
            raise NotImplementedError("REL relocations")
        symtabs = [s for s in self.sections if s.type == SHT_SYMTAB]
        if len(symtabs) != 1:
            raise NotImplementedError(f"{len(symtabs)} symbol tables")
        symtab = symtabs[0]
        symbols = np.frombuffer(data, _SYMBOL, symtab.size // 16, symtab.offset)
        strings = self.sections[symtab.link]
        table = data[strings.offset:strings.offset + strings.size]
        self.symbol_name = [text(table, n) for n in symbols["name"].tolist()]
        self.value, self.shndx = symbols["value"].tolist(), symbols["shndx"].tolist()
        self.kind = (symbols["info"] & 15).tolist()
        if any(x == SHN_COMMON for x in self.shndx):
            raise NotImplementedError("common symbols")
        self.globals = {self.symbol_name[i]: (self.shndx[i], self.value[i])
                        for i, bind in enumerate((symbols["info"] >> 4).tolist())
                        if bind and SHN_UNDEF < self.shndx[i] < SHN_LORESERVE}

        self.relocations: dict[int, list[np.ndarray]] = {}  # section -> its RELA tables
        self.group: dict[int, list[int]] = {}  # section -> the members of its COMDAT group
        self.dependents: dict[int, list[int]] = {}
        for i, s in enumerate(self.sections):
            if s.type == SHT_RELA:
                self.relocations.setdefault(s.info, []).append(
                    np.frombuffer(data, _RELA, s.size // 12, s.offset))
            elif s.type == SHT_GROUP:
                members = np.frombuffer(data, "<u4", s.size // 4, s.offset)[1:].tolist()
                for m in members:
                    self.group[m] = members
            elif s.flags & SHF_LINK_ORDER:
                self.dependents.setdefault(s.link, []).append(i)
        self.merged = {i for i, s in enumerate(self.sections)  # sections whose pieces are kept and shared one by one
                       if s.flags & SHF_MERGE and s.flags & SHF_ALLOC and s.entsize and i not in self.relocations}
        self._targets: dict[int, list[tuple[int, int]]] = {}
        self._reserved = [i for i, s in enumerate(self.sections) if s.flags & SHF_ALLOC and (
            s.type in (SHT_NOTE, SHT_INIT_ARRAY, SHT_FINI_ARRAY, SHT_PREINIT_ARRAY) or s.flags & SHF_RETAIN
            or s.name in (".ctors", ".dtors", ".init", ".fini", ".jcr"))]

    def targets(self, section: int) -> list[tuple[int, int]]:
        """(section, offset) of everything ``section``'s relocations refer to."""
        known = self._targets.get(section)
        if known is not None:
            return known
        out: list[tuple[int, int]] = []
        self._targets[section] = out
        for table in self.relocations.get(section, ()):
            for info, addend in zip(table["info"].tolist(), table["addend"].tolist()):
                sym = info >> 8
                if not sym:
                    continue
                shndx = self.shndx[sym]
                if shndx == SHN_UNDEF:
                    found = self.globals.get(self.symbol_name[sym])
                    if found is not None:  # (else a library's function: data it brings has to fit in the largest
                        out.append(found)  # free run, ``DataRegion``, or the link fails)
                elif shndx < SHN_LORESERVE:  # (STT_SECTION: the addend says where in it)
                    out.append((shndx, self.value[sym] + (addend if self.kind[sym] == 3 else 0)))
        return out

    def _piece(self, section: int, offset: int) -> tuple[int, int]:
        """The piece of a merged section that holds ``offset``, (its start, its end): an entry, or a string of them up to
        the first that is zero."""
        s = self.sections[section]
        start = end = offset // s.entsize * s.entsize
        if s.flags & SHF_STRINGS:
            def zero(at: int) -> bool:
                return not any(self.data[s.offset + at:s.offset + at + s.entsize])

            while start and not zero(start - s.entsize):
                start -= s.entsize
            while not zero(end):
                end += s.entsize
        return start, end + s.entsize

    def live(self, roots: frozenset[str]) -> tuple[set[int], dict[int, set[int]]]:
        """The sections kept for the functions ``roots``, and the kept pieces of the merged ones (by their offsets)."""
        live: set[int] = set()
        pieces: dict[int, set[int]] = {}
        work: list[int] = []

        def keep(section: int, offset: int) -> None:
            if section in self.merged:
                pieces.setdefault(section, set()).add(self._piece(section, offset)[0])
            if section not in live:
                live.add(section)
                work.append(section)

        for name in sorted(roots):
            if name not in self.globals:
                raise KeyError(f"the kernels' object does not define {name!r}")
            keep(*self.globals[name])
        for i in self._reserved:
            keep(i, 0)
        while work:
            i = work.pop()
            for member in (*self.group.get(i, ()), *self.dependents.get(i, ())):
                if member not in live and self.sections[member].type != SHT_RELA:
                    keep(member, 0)
            if self.sections[i].flags & SHF_ALLOC:
                for target in self.targets(i):
                    keep(*target)
        return live, pieces

    def demand(self, roots: frozenset[str]) -> StaticData:
        """The static data of a core that calls ``roots``."""
        live, pieces = self.live(roots)
        # output section (0-3: a bank's, "data", "bss") -> [(which of its input descriptions, input order, section)]
        outputs: dict[int | str, list[tuple[int, int]]] = {}
        for i in sorted(live):
            s = self.sections[i]
            if not s.flags & SHF_ALLOC or s.name.startswith(".text") or s.name.endswith(".init_array"):
                continue  # (program memory)
            for b in range(CORE_BANKS):
                named = s.name == f".aie.bank{b}" or s.name.startswith(f".aie.bank{b}.")
                if named or f".DM_bank{'ABCD'[b]}" in s.name:
                    outputs.setdefault(b, []).append((0 if named else 1, i))
                    break
            else:
                if s.name.startswith((".data", ".rodata")):
                    outputs.setdefault("data", []).append((int(s.name.startswith(".rodata")), i))
                elif s.name.startswith(".bss"):
                    outputs.setdefault("bss", []).append((0, i))
                else:
                    raise NotImplementedError(f"section {s.name!r} has no place in a core's linker script")
        laid = {key: self._output(sorted(inputs), pieces) for key, inputs in outputs.items()}
        data, data_align = 0, 1
        for key in ("data", "bss"):
            size, align = laid.get(key, (0, 1))
            if size:
                data, data_align = _align(data, align) + size, max(data_align, align)
        banks = [laid.get(b, (0, 1)) for b in range(CORE_BANKS)]
        return StaticData((data, data_align), tuple((size, align if size else 1) for size, align in banks))

    def _output(self, inputs: list[tuple[int, int]], pieces: dict[int, set[int]]) -> tuple[int, int]:
        """(size, alignment) of the output section of ``inputs``, as lld lays it out."""
        parts: list[tuple[int | _Merged, int]] = []  # (a section's size or a merge group's key, alignment), in place order
        merged: dict[_Merged, set[bytes]] = {}  # merge group -> its distinct pieces
        for description, i in inputs:
            s = self.sections[i]
            if i not in self.merged:
                parts.append((s.size, s.align))
                continue
            key = (description, s.name, s.flags, s.entsize, s.align)
            if key not in merged:  # (the group stands where its first section did)
                merged[key] = set()
                parts.append((key, s.align))
            merged[key].update(self.data[s.offset + a:s.offset + b] for a, b in (self._piece(i, at) for at in pieces[i]))
        size, align = 0, 1
        for part, a in parts:
            if isinstance(part, tuple):  # (each piece aligned; which one ends the group is lld's choice: the shortest)
                lengths = [len(piece) for piece in merged[part]]
                part = sum(_align(n, a) for n in lengths) - min((_align(n, a) - n for n in lengths), default=0)
            align = max(align, a)
            size = _align(size, a) + part
        return size, align


def static_data[K: Hashable](object_bytes: bytes, roots: Mapping[K, set[str]]) -> dict[K, StaticData]:
    """What the kernels' object ``object_bytes`` puts into the data memory of the cores that call ``roots``' functions."""
    obj = _Object(object_bytes)
    demand = {called: obj.demand(called) for called in {frozenset(names) for names in roots.values()}}
    return {key: demand[frozenset(names)] for key, names in roots.items()}


# --- placement --------------------------------------------------------------------------------------------------------


class _Memory:
    """A tile's data memory: its size and the disjoint ranges that are taken."""

    def __init__(self, size: int, taken: list[tuple[int, int]] | None = None) -> None:
        self.size = size
        self.taken: list[tuple[int, int]] = list(taken or ())  # sorted, disjoint, none empty

    def take(self, start: int, end: int) -> None:
        if start < end:
            insort(self.taken, (start, end))

    def free(self, start: int, end: int) -> None:
        if start < end:
            self.taken.remove((start, end))

    def is_free(self, start: int, end: int) -> bool:
        return 0 <= start <= end <= self.size and all(e <= start or s >= end for s, e in self.taken if start < end)

    def gaps(self, lo: int = 0, hi: int | None = None) -> Iterator[tuple[int, int]]:
        """Every maximal free run (start, end) of [lo, hi), lowest first."""
        hi = self.size if hi is None else min(hi, self.size)
        cursor = max(lo, 0)
        for s, e in self.taken:
            if e <= cursor:
                continue
            if s >= hi:
                break
            if s > cursor:
                yield cursor, s
            cursor = e
        if cursor < hi:
            yield cursor, hi

    def largest_gap(self) -> int:
        return max((e - s for s, e in self.gaps()), default=0)

    def tightest(self, lo: int, hi: int, *, size: int, align: int) -> int | None:
        """The aligned start in the gap of [lo, hi) that ``size`` bytes fill best."""
        best, slack = None, 0
        for s, e in self.gaps(lo, hi):
            at = _align(s, align)
            if at + size <= e and (best is None or e - s - size < slack):
                best, slack = at, e - s - size
        return best


@dataclass(slots=True)
class _Item:
    buffer: Buffer
    size: int
    align: int  # of an address the search chooses
    section_align: int  # the kernels' sections' own, for the reserved extents
    banks: list[int]  # allowed banks (empty: any)
    initialized: bool
    at: int = 0
    bank: int = 0


@dataclass
class _Tile:
    memory: _Memory
    banks: int
    bank_size: int
    core: bool
    guard: int  # bytes at the start an initialized buffer must not cover

    def bank_of(self, address: int) -> int:
        return address // self.bank_size if 0 <= address < self.memory.size else -1


def _candidates(item: _Item, tile: _Tile, *, start_bank: int, cap: int) -> list[tuple[int, int]]:
    """Every (address, bank) ``item`` could take now, best first."""
    memory, size, align = tile.memory, item.size, item.align
    if tile.guard and item.initialized and memory.is_free(0, tile.guard):  # (no aligned start lies inside a taken word)
        memory = _Memory(memory.size, memory.taken)
        memory.take(0, tile.guard)
    ranked: list[tuple[tuple[int, ...], int, int]] = []  # (rank, address, bank)
    if item.banks:
        ranges = [(b * tile.bank_size, (b + 1) * tile.bank_size) for b in item.banks]
        if len(item.banks) == 2 and item.banks[1] == item.banks[0] + 1:
            ranges.append((ranges[0][0], ranges[1][1]))
        for lo, hi in ranges:
            for s, e in memory.gaps(lo, hi):
                low = _align(s, align)
                if low + size > e:
                    continue
                for at in (low, max((e - size) // align * align, low)):
                    bank = tile.bank_of(at)
                    if bank not in item.banks:
                        continue
                    trial = _Memory(memory.size, memory.taken)
                    trial.take(at, at + size)
                    touched = (tile.bank_of(at + size - 1) - bank + 1) if size else 1
                    ranked.append(((touched, -trial.largest_gap(), 0, 0, at), at, bank))
    else:
        gaps = list(memory.gaps())
        runs = sorted((e - s for s, e in gaps), reverse=True)
        largest, second = (runs + [0, 0])[:2]
        probes = [memory.tightest(b * tile.bank_size, (b + 1) * tile.bank_size, size=size, align=align)
                  for b in range(tile.banks)]
        probes.append(memory.tightest(0, memory.size, size=size, align=align))  # (straddling banks)
        if tile.bank_size % align == 0:
            probes.append(memory.tightest(0, memory.size, size=size, align=tile.bank_size))
        for at in probes:
            if at is None or (bank := tile.bank_of(at)) < 0:
                continue
            touched = 1 if not size else (at + size - 1) // tile.bank_size - at // tile.bank_size + 1
            s, e = next(((s, e) for s, e in gaps if s <= at < e), (0, 0))
            elsewhere = second if e - s == largest else largest
            left = min(max(elsewhere, at - s, e - (at + size)), cap)
            slack = e - s - size if at >= s and at + size <= e else 0
            ranked.append(((touched, -left if tile.core else 0, (bank - start_bank) % tile.banks, slack, at), at, bank))
    ranked.sort(key=lambda c: c[0])
    out: list[tuple[int, int]] = []
    seen: set[int] = set()
    for _, at, bank in ranked:
        if at not in seen:
            seen.add(at)
            out.append((at, bank))
    if size and not item.banks:  # both flush ends of every gap, behind every ranked address
        last: set[int] = set()
        for s, e in memory.gaps():
            low = _align(s, align)
            if low + size <= e:
                last.update((low, max((e - size) // align * align, low)))
        out += [(at, tile.bank_of(at)) for at in sorted(last - seen) if tile.bank_of(at) >= 0]
    return out


def _search(order: list[_Item], tile: _Tile) -> bool:
    """Places ``order`` depth first, each item's addresses in rank order."""
    failed: set[tuple[int | tuple[int, int], ...]] = set()  # (next item, the free runs) that lead to no layout
    budget = BUDGET
    memory = tile.memory

    def run(index: int, start_bank: int, remaining: int) -> bool:
        nonlocal budget
        if index == len(order):
            return True
        if failed and (index, *memory.gaps()) in failed:
            return False
        item = order[index]
        rest = remaining - item.size
        for at, bank in _candidates(item, tile, start_bank=start_bank, cap=rest):
            if budget <= 0:
                return False
            budget -= 1
            item.at, item.bank = at, bank
            memory.take(at, at + item.size)
            if run(index + 1, start_bank if item.banks else (bank + 1) % tile.banks, rest):
                return True
            memory.free(at, at + item.size)
        if budget > 0:
            failed.add((index, *memory.gaps()))
        return False

    return run(0, 0, sum(x.size for x in order))


def _place(position: Tile, items: list[_Item], stack: int | None) -> None:
    """The addresses and banks of one tile's buffers."""
    row = position[1]
    if row == 0:
        raise NotImplementedError(f"buffers in the shim tile {position}")
    banks = MEM_BANKS if row == 1 else CORE_BANKS
    size = MEM_MEMORY if row == 1 else CORE_MEMORY
    tile = _Tile(_Memory(size), banks, size // banks, stack is not None, 0)
    if stack is not None:
        tile.memory.take(0, min(stack, size))
    bus = MEM_ALIGN if row == 1 else BUS_ALIGN

    pinned = [(x.buffer.address, x) for x in items if x.buffer.address is not None]
    for at, x in sorted(pinned, key=lambda p: p[0]):
        b = x.buffer
        bank = tile.bank_of(at)
        if at % x.section_align or at % bus:
            raise ValueError(f"buffer {b.name}: address {at:#x} is not aligned")
        if bank < 0 or at + x.size > size or not tile.memory.is_free(at, at + x.size):
            raise ValueError(f"buffer {b.name}: {x.size} bytes at {at:#x} of tile {position} are not free")
        if b.bank is not None and b.bank != bank:
            raise ValueError(f"buffer {b.name}: address {at:#x} is not in bank {b.bank}")
        x.at, x.bank = at, bank
        tile.memory.take(at, at + x.size)
    # an initialized buffer keeps off the first word of the column 0 memory tile, which does not keep its value
    tile.guard = MEM_ALIGN if position == (0, 1) else 0

    free = [x for x in items if x.buffer.address is None and not x.banks]
    free += [x for x in items if x.buffer.address is None and x.banks]
    order = sorted(free, key=lambda x: (not x.banks, len(x.banks), -x.size))
    if not _search(order, tile):
        need = sum(x.size for x in items)
        raise NotImplementedError(
            f"tile {position}: no layout found of its {len(items)} buffers ({need} bytes, stack {stack or 0})")


def assign(device: Device, sizes: Mapping[Tile, StaticData]) -> None:
    """Adds the buffers of the kernels' static data (``sizes``: every core's) to ``device``, and gives every buffer of the
    device its address and bank (in place)."""
    stacks = {c.tile: c.stack for c in device.cores}
    names = {b.name for b in device.buffers}
    section_align: dict[str, int] = {}

    def reserve(name: str, tile: Tile, *, size: int, align: int, kind: str, bank: int | None = None) -> None:
        if name in names:
            raise ValueError(f"device {device.name} already has a buffer {name}: its buffers are assigned")
        device.buffers.append(Buffer(name, tile, MemType((size,), "i8"), bank=bank, kind=kind))
        section_align[name] = align

    for core in device.cores:
        col, row = core.tile
        entry = sizes[core.tile]
        size, align = entry.data
        if size > 0:
            reserve(f"core_data_{col}_{row}", core.tile, size=size, align=align, kind="core_data")
        for bank, (size, align) in enumerate(entry.banks):
            if size > 0:
                reserve(f"bank_reserved_{col}_{row}_{bank}", core.tile, size=size, align=align, kind="bank_reserved",
                        bank=bank)

    tiles: dict[Tile, list[_Item]] = {}
    for b in device.buffers:
        size, row = b.type.nbytes, b.tile[1]
        bus = MEM_ALIGN if row == 1 else (VECTOR_ALIGN if size >= VECTOR_ALIGN else BUS_ALIGN)
        own = section_align.get(b.name, 1)
        limit = MEM_BANKS if row == 1 else CORE_BANKS
        if b.bank is not None and not 0 <= b.bank < limit:
            raise ValueError(f"buffer {b.name}: there is no bank {b.bank}")
        tiles.setdefault(b.tile, []).append(
            _Item(b, size, max(bus, own), own, [] if b.bank is None else [b.bank], b.init is not None))
    placed: list[_Item] = []
    for position, items in tiles.items():
        _place(position, items, stacks.get(position))
        placed += items
    for x in placed:  # (only now: a failure leaves the addresses as they were)
        x.buffer.address, x.buffer.bank = x.at, x.bank


# --- what a linker script needs ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataRegion:
    """The ranges (start, length), relative to the tile's data memory, of a core's linker script."""

    stack: tuple[int, int]
    data: tuple[int, int]  # ``.data``, ``.rodata``, ``.bss``
    banks: tuple[tuple[int, int], ...]  # one per bank: its pinned sections
    reserved: bool  # ``data`` is a buffer of its own; False: the largest free run, which the banks' regions may cover

    def memory(self) -> str:
        """The script's ``MEMORY`` block."""
        start, length = self.data
        origin, end = CORE_BASE + start, CORE_BASE + start + length
        data_origin, data_end = f"0x{origin:X}", f"0x{end:X}"
        if not self.reserved:  # ``data`` starts behind what a bank's sections take of it
            for bank, (at, size) in enumerate(self.banks):
                at += CORE_BASE
                if size == 0 or at >= end or at + size <= origin:
                    continue
                sec = f".aie.bank{bank}"
                data_origin = (f"MAX({data_origin}, (SIZEOF({sec}) != 0 ? MIN({data_end}, "
                               f"(ADDR({sec}) + SIZEOF({sec}))) : 0))")
        size = f"0x{length:X}" if self.reserved else f"{data_end} - {data_origin}"
        lines = ["MEMORY", "{", f"   program (RX) : ORIGIN = 0, LENGTH = 0x{PROGRAM_MEMORY:X}",
                 f"   data (!RX) : ORIGIN = {data_origin}, LENGTH = {size}"]
        lines += [f"   bank{b} (!RX) : ORIGIN = 0x{CORE_BASE + at:X}, LENGTH = 0x{n:X}"
                  for b, (at, n) in enumerate(self.banks)]
        return "\n".join([*lines, "}", ""])


def _largest_run(lo: int, hi: int, taken: list[tuple[int, int]]) -> tuple[int, int]:
    """(start, length) of the largest vector-aligned free run of [lo, hi); the ranges ``taken`` may overlap."""
    best = (0, 0)
    cursor = lo
    for start, end in [*sorted((s, e) for s, e in taken if s != e), (hi, hi)]:
        start, end = max(start, lo), min(end, hi)
        if start > end:
            continue
        at = _align(cursor, VECTOR_ALIGN)
        if at < start and start - at > best[1]:
            best = (at, start - at)
        cursor = max(cursor, end)
        if cursor >= hi:
            break
    return best


def data_region(device: Device, tile: Tile) -> DataRegion:
    """The stack, data and bank ranges of the core of ``tile`` (the device's buffers have addresses)."""
    core = next((c for c in device.cores if c.tile == tile), None)
    if core is None:
        raise ValueError(f"device {device.name} has no core on tile {tile}")
    buffers: list[tuple[Buffer, int, int]] = []  # (buffer, its address, its end)
    for b in device.buffers:
        if b.tile == tile:
            if b.address is None:
                raise ValueError(f"buffer {b.name} has no address")
            buffers.append((b, b.address, b.address + b.type.nbytes))
    stack = (0, core.stack)
    data = next(((at, end - at) for b, at, end in buffers if b.kind == "core_data"), None)
    reserved = data is not None
    if data is None:
        data = _largest_run(0, CORE_MEMORY, [stack, *((at, end) for _, at, end in buffers)])
    pinned = {b.bank: (at, end - at) for b, at, end in buffers if b.kind == "bank_reserved"}
    occupied = [stack, *((at, end) for b, at, end in buffers if b.kind != "bank_reserved")]
    bank_size = CORE_MEMORY // CORE_BANKS
    banks = []
    for bank in range(CORE_BANKS):
        run = pinned.get(bank)
        if run is None:
            run = _largest_run(bank * bank_size, (bank + 1) * bank_size, occupied)
            if not run[1]:
                run = (bank * bank_size, 0)
        banks.append(run)
    return DataRegion(stack, data, tuple(banks), reserved)

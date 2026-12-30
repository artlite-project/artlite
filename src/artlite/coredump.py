"""A hung dispatch's array state, decoded against the designs that ran it: where each core and DMA channel stopped.

Where the state comes from (``DispatchError.dump`` / ``.registers``; ``.dump_note`` says which, or why there is none):

- the driver's dump at its hang detection, when its auto coredump is on (``sudo scripts/npu-coredump on``; Linux's
  xdna-driver module): every tile's address space, ``TILE_BYTES`` a tile from address 0, ``ROWS`` tiles a column in
  row order (data memory, program memory at 0x20000, the registers). Only that dump is safe: the firmware stops a
  running context to dump it (``HwContext.coredump`` during a dispatch ends in a hang detection), and a dump after a
  hang detection that kept none shows the array after its reset and hangs the context's next command;
- else the registers the wait read once the dispatch had run ``ARTLITE_HANG_DUMP`` ms (``npu_regs.hang_registers``;
  register reads leave a running array alone), and a design's own words (``Kernel.watch``: the code pages' state).

``report`` says, per tile that is not idle: a core's status (its stalls, done, halts), its PC and LR as functions of
its ELF or of the code page it runs, its SP against its stack (outside it: an overflow or a miscompiled frame); a DMA
channel's state, stalls and errors, and the lock its current BD acquires with the lock's value; the locks that hold a
value. With a dump besides: program memory against the ELF (a code page: which one is loaded; the 8 KB bank that a
running core fetches from reads as zeros, which say nothing: ``_differs``) and the instructions around a stalled core's
PC. ``annotate`` adds the report to a DispatchError and keeps the state in the cache
(``save``: ``hangs/`` of the toolchain's directory, the last ``KEEP``), which ``python -m artlite.coredump FILE``
reports again (``--words``, ``--buffer``: a dump's words). ``read`` takes the same registers from a context at any
time: a design's rest state to compare a hang's with.

The designs (``Design``): a design's build, the devices of it that may have run (a fused program's configurations; none:
any) and its code pages. A core's functions are its ELF's, its stack and buffers its linker script's (``Programs``).
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from . import build_dir, npu_regs
from .build_dir import CORES, Build, Temps
from .npu_regs import CORE_TILE, DmaStatus, tile_map

if TYPE_CHECKING:
    from .operators.paging import Pager

TILE_BYTES = 1 << 20  # (a dump's tile: its address space from 0)
ROWS = 6  # (a column's tiles: the shim, the memory tile, 4 core tiles)
KEEP = 8  # saved states kept (``save``)
_PM = CORE_TILE.program[0]
_OWN_DM = 0x70000  # (a core's own data memory in its address space: its stack, its own buffers)
_LOCK_MASK = 0x3F  # (a lock's value: 6 bits)
# a core's address of a data memory, in 64 KB -> its tile's (column, row) offset: south, west, north, its own
_SIDES = {4: (0, -1), 5: (-1, 0), 6: (0, 1), 7: (0, 0)}
_DISASSEMBLE = 4  # stalled cores' PCs disassembled at most (``report``)
_CANDIDATES = 32  # a core's devices compared with its program memory at most (more: name the design's devices)
_STALLS = 0x2FFFFC  # (a core's status bits that stop it: stalls, halts)


# --- the state --------------------------------------------------------------------------------------------------------


class State:
    """The array's words: a dump's (``dump``: uint32, every tile's address space) or registers read (``registers``:
    rows of column, row, address, value)."""

    def __init__(self, *, dump: np.ndarray | None = None, registers: np.ndarray | None = None):
        if dump is not None:
            self.dump = np.asarray(dump, np.uint32).ravel()
            tiles, rest = divmod(self.dump.size * 4, TILE_BYTES)
            if rest or tiles % ROWS:
                raise ValueError(f"a dump of {self.dump.size * 4} bytes: not {ROWS} tiles of {TILE_BYTES} a column")
            self.columns = tiles // ROWS
            self._regs: dict[tuple[int, int, int], int] = {}
        else:
            r = np.asarray(registers, np.uint32).reshape(-1, 4)
            self.dump = None
            self._regs = {(int(c), int(w), int(a)): int(v) for c, w, a, v in r}
            self.columns = int(r[:, 0].max()) + 1 if r.size else 0

    @classmethod
    def of(cls, e: BaseException) -> State | None:
        """A DispatchError's state (None: it has none)."""
        dump, regs = getattr(e, "dump", None), getattr(e, "registers", None)
        return cls(dump=dump) if dump is not None else cls(registers=regs) if regs is not None else None

    @property
    def dense(self) -> bool:
        return self.dump is not None

    def tiles(self) -> list[tuple[int, int]]:
        if self.dense:
            return [(c, r) for c in range(self.columns) for r in range(ROWS)]
        return sorted({(c, r) for c, r, _ in self._regs})

    def word(self, col: int, row: int, addr: int) -> int | None:
        """The word at ``addr`` of tile (col, row), None where the state lacks it."""
        if self.dump is None:
            return self._regs.get((col, row, addr))
        if not (0 <= col < self.columns and 0 <= row < ROWS and 0 <= addr < TILE_BYTES):
            return None
        return int(self.dump[((col * ROWS + row) * TILE_BYTES + addr) // 4])

    def words(self, col: int, row: int, addr: int, n: int) -> np.ndarray | None:
        """``n`` words from ``addr`` of tile (col, row) (a dump's; None from registers)."""
        if self.dump is None or not (0 <= col < self.columns and 0 <= row < ROWS):
            return None
        at = ((col * ROWS + row) * TILE_BYTES + addr) // 4
        return self.dump[at:at + n]


# --- the designs ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pages:
    """A design's code pages (``paging.Pager``'s, what a report reads): where they go, the data-memory word that holds
    the loaded page's id (tile-local; 0: none), the cores that load them, the pages' names in id order."""

    slot: int
    state: int
    cores: tuple[tuple[int, int], ...]
    names: tuple[str, ...]

    @classmethod
    def of(cls, pager: Pager) -> Pages:
        return cls(pager.slot, pager.state, tuple(tuple(t) for t in pager.cores), tuple(pager.pages))


@dataclass(frozen=True)
class Design:
    """A design a hung dispatch ran: its build, the devices of it that may have run (a fused program's configurations;
    empty: any of the build's), its code pages."""

    build: Build
    devices: tuple[str, ...] = ()
    pages: tuple[Pages, ...] = ()

    @classmethod
    def of(cls, d: dict) -> Design:
        return cls(Build(d["build"]["path"]), tuple(d["devices"]),
                   tuple(Pages(p["slot"], p["state"], tuple(tuple(t) for t in p["cores"]), tuple(p["names"]))
                         for p in d["pages"]))

    def pages_of(self, col: int, row: int) -> Pages | None:
        return next((p for p in self.pages if (col, row) in p.cores), None)


_SCRIPT_RUN = re.compile(r"\.\s*=\s*(0x[0-9A-Fa-f]+|\d+);\s*(\w+)\s*=\s*\.;\s*\.\s*\+=\s*(0x[0-9A-Fa-f]+|\d+);")
_STACK = "_sp_start_value_DM_stack"


@dataclass
class Image:
    """A core's linked program (``elf``, its file's ``name``): its functions [start, end), its code (from address 0, or a page's from its
    slot), its stack [start, end) and buffers by the linker script (core addresses)."""

    name: str
    elf: bytes = field(repr=False)
    functions: list[tuple[int, int, str]]
    code: bytes
    code_at: int
    stack: tuple[int, int] | None = None
    buffers: list[tuple[int, int, str]] = field(default_factory=list)

    def symbol(self, addr: int) -> str | None:
        """``function+0x..`` of a code address (None: no function holds it)."""
        for start, end, name in self.functions:
            if start <= addr < end:
                return f"{short_name(name)}+{addr - start:#x}" if addr != start else short_name(name)
        return None

    def buffer(self, addr: int) -> str | None:
        for start, end, name in self.buffers:
            if start <= addr < end:
                return f"{name}+{addr - start:#x}" if addr != start else name
        return None


def _image(name: str, elf: bytes, *, section: str = ".text", script: str = "",
           buffers: Mapping[str, str] | None = None) -> Image:
    """The linked program ``elf``; ``buffers``: the design's names of its buffer symbols."""
    from .elf_parser import read_object

    obj = read_object(elf)
    sec = obj.section(section)
    funcs = sorted({(s.value, s.size, s.name) for s in obj.symbols if s.is_function and s.section_index and s.name})
    spans = []
    for k, (start, size, fn) in enumerate(funcs):
        end = start + size if size else (funcs[k + 1][0] if k + 1 < len(funcs) else start + 1)
        if end > start:
            spans.append((start, end, fn))
    _demangle([fn for _, _, fn in spans])
    img = Image(name, elf, spans, sec.data if sec is not None else b"", sec.addr if sec is not None else 0)
    for at, buffer, size in _SCRIPT_RUN.findall(script):
        span = (int(at, 0), int(at, 0) + int(size, 0), buffer)
        if buffer == _STACK:
            img.stack = span[:2]
        else:
            img.buffers.append((*span[:2], (buffers or {}).get(buffer, buffer)))
    return img


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


class Programs:
    """The linked programs of a design's cores and code pages, read from its build's intermediates ``temps``."""

    def __init__(self, design: Design, temps: Temps):
        self.design, self._temps = design, temps
        self._devices: dict[tuple[int, int], list[str]] = {}
        for core in temps.cores():
            self._devices.setdefault((core.col, core.row), []).append(core.device)
        self._images: dict[object, Image | None] = {}

    def devices(self, col: int, row: int) -> list[str]:
        """The devices with a program for core tile (col, row)."""
        return self._devices.get((col, row), [])

    def core(self, device: str, col: int, row: int) -> Image | None:
        """The program of ``device``'s core (col, row)."""
        core = build_dir.Core(device, col, row)
        if core not in self._images:
            path = self._temps.elf(core)
            elf, script = _read(path), _read(self._temps.script(core)) or b""
            self._images[core] = _image(os.path.basename(path), elf, script=script.decode(),
                                        buffers=self._temps.table[core].buffers) if elf is not None else None
        return self._images[core]

    def page(self, pages: Pages, name: str) -> Image | None:
        """A code page's functions and code (its ELF: the first core's link with the page; the cores that share it place
        their own buffers)."""
        key = pages.cores[0], name
        if key not in self._images:
            file = self.design.build.page_elf(*key)
            try:
                self._images[key] = _image(os.path.basename(file), self.design.build.read(file), section=".ptxt")
            except FileNotFoundError:
                self._images[key] = None
        return self._images[key]


@contextlib.contextmanager
def programs(designs: Iterable[Design]) -> Generator[list[Programs]]:
    """The programs of those of ``designs`` whose builds are there."""
    designs = [d for d in designs if os.path.isdir(d.build.path)]
    with contextlib.ExitStack() as stack:  # (each build once: its lock; in one order in every process)
        temps = {b: stack.enter_context(b.files(CORES)) for b in sorted({d.build for d in designs}, key=lambda b: b.path)}
        yield [Programs(d, temps[d.build]) for d in designs]


def _demangle(names: Iterable[str]) -> None:
    with contextlib.suppress(Exception):  # (no demangler: the mangled names)
        from .measure_ii.demangle import demangle_all

        demangle_all(names)


def short_name(name: str) -> str:
    try:
        from .measure_ii.demangle import cached_name, function_name

        full = cached_name(name)
        return (function_name(full) or name) if full else name
    except Exception:  # noqa: BLE001
        return name


# --- decoding ---------------------------------------------------------------------------------------------------------


_SIDE = {"S": (0, -1), "W": (-1, 0), "N": (0, 1), "E": (0, 0)}  # (a core's memory stall / lock stall: whose tile)


@dataclass
class Core:
    """A core's registers (None: not in the state) and what its program says about them."""

    col: int
    row: int
    status: int
    pc: int | None
    sp: int | None
    lr: int | None
    image: Image | None = None  # (its ELF; on a code page, that page's functions and code)
    resident: Image | None = None  # (on a code page: its own ELF, the code below the page)
    device: str | None = None
    page: str | None = None  # (the code page it runs: ``Pages``)
    where: list[str] = field(default_factory=list)  # (which configuration, which page)
    notes: list[str] = field(default_factory=list)  # (what is wrong: its stack, its program memory)

    @property
    def flags(self) -> list[str]:
        out = []
        for bit, name in npu_regs.CORE_STATUS_BITS.items():
            if bit and self.status >> bit & 1:
                if name[-2:] in (" S", " W", " N", " E") and "stall" in name:
                    dc, dr = _SIDE[name[-1]]
                    name = f"{name[:-2]} on {'its own tile' if not dc and not dr else (self.col + dc, self.row + dr)}"
                out.append(name)
        return out

    @property
    def state(self) -> str:
        if self.status & 1 << 1:
            return "reset"
        if not self.status & 1:
            return "done" if self.status & 1 << 20 else "disabled"
        if self.status & 1 << 20:
            return "done"
        return "stalled" if self.status & _STALLS else "running"


@dataclass
class Channel:
    """A DMA channel that is not idle: its tile, direction and number, its status, the lock its current BD acquires
    (the tile that holds it, its id there, the value it needs: ``BdLocks.acq_value``) and that lock's value."""

    col: int
    row: int
    s2mm: bool
    channel: int
    status: DmaStatus
    lock: tuple[int, int, int, int] | None = None  # (column, row, lock, acq_value)
    value: int | None = None

    @property
    def name(self) -> str:
        return f"{'S2MM' if self.s2mm else 'MM2S'} {self.channel}"


def _lock_tile(col: int, row: int, lock: int) -> tuple[int, int, int]:
    """The tile and its own lock number of the lock id ``lock`` of a BD of tile (col, row): a memory tile's ids 0-63
    are its west neighbour's, 64-127 its own, 128-191 its east neighbour's."""
    if row != 1:
        return col, row, lock
    return col + lock // 64 - 1, row, lock % 64


def lock_values(state: State, col: int, row: int) -> list[int | None]:
    t = tile_map(row)
    return [None if (w := state.word(col, row, a)) is None else w & _LOCK_MASK
            for a in range(t.locks[0], t.locks[1], npu_regs.LOCK_STRIDE)]


def channels(state: State) -> list[Channel]:
    """The DMA channels that are not idle, in tile order."""
    out = []
    for col, row in state.tiles():
        t = tile_map(row)
        for k, reg in enumerate(t.status_registers):
            if (w := state.word(col, row, reg)) is None or (s := DmaStatus.of(w)).idle:
                continue
            s2mm = k < t.s2mm_channels
            ch = Channel(col, row, s2mm, k if s2mm else k - t.s2mm_channels, s)
            bd = state.word(col, row, t.bd_register(s.bd, t.lock_word.word)) if s.bd < t.n_bds else None
            if bd is not None and (f := t.bd_locks(bd)).valid and f.acq_enable:
                lc, lr, lk = _lock_tile(col, row, f.acq_id)
                ch.lock = (lc, lr, lk, f.acq_value)
                v = state.word(lc, lr, tile_map(lr).locks[0] + npu_regs.LOCK_STRIDE * lk)
                ch.value = None if v is None else v & _LOCK_MASK
            out.append(ch)
    return out


def _grants(need: int, value: int) -> bool:
    """Whether a lock of ``value`` grants an acquire of ``need`` (a BD's acq_value: <= 0 a value >= -need, else
    exactly ``need``)."""
    return value >= -need if need <= 0 else value == need


def cores(state: State, designs: Sequence[Design] = ()) -> list[Core]:
    """Every core tile's state, its program resolved against ``designs`` (the first that has one for it)."""
    with programs(designs) as found:
        return [_core(state, found, *tile) for tile in state.tiles()
                if tile[1] >= 2 and state.word(*tile, npu_regs.CORE_STATUS) is not None]


def _core(state: State, found: Sequence[Programs], col: int, row: int) -> Core:
    core = Core(col, row, state.word(col, row, npu_regs.CORE_STATUS) or 0, state.word(col, row, npu_regs.CORE_PC),
                state.word(col, row, npu_regs.CORE_SP), state.word(col, row, npu_regs.CORE_LR))
    any(_resolve(state, p, core) for p in found)
    return core


def _resolve(state: State, found: Programs, core: Core) -> bool:
    """Name ``core``'s program from a design's: its device (several candidates: the one whose code program memory holds,
    else one PC and LR per candidate), the code page it runs, its program memory against the ELF. Whether the design
    has an ELF for the core."""
    col, row, design = core.col, core.row, found.design
    have = found.devices(col, row)
    devs = [d for d in design.devices if d in have] or list(have)
    if not devs:
        return False
    if len(devs) > _CANDIDATES:
        core.where.append(f"one of {len(devs)} configurations of {design.build.name}")
        return True
    pages = design.pages_of(col, row)
    end = pages.slot if pages is not None else None
    images = [(d, img) for d in devs if (img := found.core(d, col, row)) is not None]
    if not images:
        return False
    if len(images) > 1 and state.dense:
        scored = sorted((_differs(state, core, img, end)[0], k) for k, (_, img) in enumerate(images))
        best = [images[k] for n, k in scored if n == scored[0][0]]
        images = best if core.state == "running" else best[:1]  # (a running core's dump may fit several)
    if len(images) > 1:
        names = sorted({f"{d}: PC {img.symbol(core.pc) if core.pc is not None else None}" for d, img in images})
        core.where.append(f"one of {len(images)} configurations ({'; '.join(names[:4])}"
                          f"{'; ...' if len(names) > 4 else ''})")
        return True
    core.device, core.image = images[0]
    if len(devs) > 1 or design.devices:
        core.where.append(f"configuration {core.device}")
    if state.dense:
        n, first = _differs(state, core, core.image, end)
        if n:
            core.notes.append(f"program memory differs from {core.image.name} in {n} words from "
                              f"{first:#x}")
    if pages is not None:
        _page(state, found, pages, core)
    if core.sp is not None and core.image.stack is not None and not \
            core.image.stack[0] <= core.sp <= core.image.stack[1]:
        lo, hi = core.image.stack
        core.notes.append(f"SP {core.sp:#x} OUTSIDE its stack {lo:#x}..{hi:#x}: an overflow, or a miscompiled "
                          "frame or call (the npu-debugging skill)")
    return True


def _differs(state: State, core: Core, img: Image, end: int | None) -> tuple[int, int]:
    """(words of ``core``'s program memory that differ from the image's code below ``end``, the first one's address).
    A dump's read that meets an instruction fetch of its bank (8 KB) gives 0, so a running core's zeros do not count: its
    whole bank reads so, in a hardware loop too. A core that waits or is done does not fetch."""
    code = img.code[:None if end is None else max(0, end - img.code_at)]
    n = len(code) // 4
    pm = state.words(core.col, core.row, _PM + img.code_at, n)
    if pm is None or n == 0:
        return 0, 0
    wrong = pm[:n] != np.frombuffer(code[:4 * n], np.uint32)
    diff = np.flatnonzero(wrong & (pm[:n] != 0) if core.state == "running" else wrong)
    return len(diff), (img.code_at + 4 * int(diff[0])) if len(diff) else 0


def _page(state: State, found: Programs, pages: Pages, core: Core) -> None:
    """The code page ``core`` runs: its state word's id (a dump: the page whose code the slot holds besides)."""
    w = state.word(core.col, core.row, pages.state)
    name = None
    if w is not None:
        name = pages.names[w - 1] if 0 < w <= len(pages.names) else None
        core.where.append(f"page {name}" if name else "no page" if w == 0 else f"page state {w:#x}: NOT a page")
    if state.dense:
        held = [n for n in pages.names if (img := found.page(pages, n)) is not None
                and not _differs(state, core, img, None)[0]]
        if name is not None and name not in held:
            core.notes.append(f"the slot holds {f'page {held[0]}' if held else 'none of the pages'}, not page {name}")
            name = held[0] if held else None
    core.page = name
    if name is not None and (img := found.page(pages, name)) is not None:  # (its functions: the resident ones
        # too, at the same addresses on every core that shares the page)
        core.resident, core.image = core.image, replace(img, stack=core.image.stack, buffers=core.image.buffers)


# --- the report -------------------------------------------------------------------------------------------------------


def _tiles(tiles: Sequence[tuple[int, int]]) -> str:
    """Tiles as "(c, r)", or per row its columns' runs: "(0-3, 2) (5, 2)"."""
    by_row: dict[int, list[int]] = {}
    for c, r in tiles:
        by_row.setdefault(r, []).append(c)
    out = []
    for r, cs in sorted(by_row.items()):
        cs = sorted(cs)
        start = prev = cs[0]
        for c in [*cs[1:], None]:
            if c is not None and c == prev + 1:
                prev = c
                continue
            out.append(f"({start}{f'-{prev}' if prev != start else ''}, {r})")
            if c is not None:
                start = prev = c
    return " ".join(out)


def _group(lines: Iterable[tuple[tuple[int, int], str]], one: str, many: str) -> list[str]:
    """Lines of tiles, those with the same description in one."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for tile, text in lines:
        groups.setdefault(text, []).append(tile)
    return [f"{one if len(ts) == 1 else many} {_tiles(ts)}: {text}" for text, ts in groups.items()]


def _describe_core(core: Core) -> str:
    parts = [", ".join(core.flags) or core.state if core.state != "done" else "done"]
    img = core.image
    if core.pc is not None and core.state != "done":
        sym = img.symbol(core.pc) if img is not None else None
        parts.append(f"PC {core.pc:#x}{f' = {sym}' if sym else ''}")
        if core.lr is not None and img is not None and (lr := img.symbol(core.lr)):
            parts.append(f"LR = {lr}")
        if core.sp is not None and img is not None and img.stack is not None and not core.notes:
            parts.append(f"stack {core.sp - img.stack[0]} of {img.stack[1] - img.stack[0]} B")
    return "; ".join(parts + core.where + core.notes)


def _describe_channel(ch: Channel) -> str:
    s = ch.status
    state = {0: "idle", 1: "starting", 2: "running"}.get(s.state, f"state {s.state}")
    parts = [f"{state}, BD {s.bd}" + (f", {s.queue} queued" if s.queue else "")]
    if s.lock_acquire:
        parts.append("waits to acquire its BD's lock")
    if s.lock_release:
        parts.append("waits to release its BD's lock")
    if s.stream:
        parts.append("no data comes (stream starvation)" if ch.s2mm else "the stream takes nothing (backpressure)")
    if s.tct:
        parts.append("waits to send its task token")
    if s.errors:
        parts.append("ERRORS " + ", ".join(n for b, n in npu_regs.DMA_ERRORS.items() if s.errors >> (b - 8) & 1))
    if s.overflow:
        parts.append("its task queue OVERFLOWED")
    if ch.lock is not None:
        lc, lr, lk, need = ch.lock
        where = "" if (lc, lr) == (ch.col, ch.row) else f" of ({lc}, {lr})"
        want = f">= {-need}" if need <= 0 else f"== {need}"
        held = f", holds {ch.value}" + ("" if _grants(need, ch.value) else ": not granted") if ch.value is not None \
            else ""
        parts.append(f"its BD acquires lock {lk}{where} {want}{held}")
    return "; ".join(parts)


def _disassembly(img: Image, pc: int) -> list[str]:
    """The instructions of ``img`` around ``pc`` ("->": the one at it)."""
    from .operators import toolchain

    # (from the function's start: a start inside an instruction decodes nonsense, or aborts llvm-objdump)
    start = next((a for a, b, _ in img.functions if a <= pc < b), pc & ~0xF)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, img.name)
        with open(path, "wb") as f:
            f.write(img.elf)
        out = subprocess.run([toolchain.peano_tool("llvm-objdump"), "-d", "--no-show-raw-insn", "--triple=aie2p",
                              f"--start-address={start:#x}", f"--stop-address={pc + 0x10:#x}", path],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    lines = [ln.rstrip() for ln in out.splitlines() if re.match(r"\s+[0-9a-f]+:", ln)]
    lines = [ln for ln in lines if int(ln.split(":")[0], 16) >= pc - 0x20]
    at = [int(ln.split(":")[0], 16) for ln in lines]
    mark = max((k for k, a in enumerate(at) if a <= pc), default=None)
    return [("  -> " if k == mark else "     ") + ln.strip() for k, ln in enumerate(lines)]


def report(state: State, designs: Sequence[Design] = (), *, note: str = "") -> str:
    """The array state as text: a summary, then the cores, DMA channels and locks that are not idle (module
    docstring)."""
    cs, chs = cores(state, designs), channels(state)
    stalled = [c for c in cs if c.state == "stalled"]
    counts = {}
    for c in cs:
        counts[c.state] = counts.get(c.state, 0) + 1
    src = "dump" if state.dense else "registers"
    head = f"array state ({src}: {note or 'given'}), {state.columns} columns: cores " + \
        ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + f"; {len(chs)} DMA channels not idle"
    out = [head]
    out += _group((((c.col, c.row), _describe_core(c)) for c in cs if c.state not in ("done", "disabled")
                   or c.notes), "core", "cores")
    for kind, one, many in ((2, "core tile", "core tiles"), (1, "memtile", "memtiles"), (0, "shim", "shims")):
        out += _group((((ch.col, ch.row), f"DMA {ch.name}: {_describe_channel(ch)}") for ch in chs
                       if min(ch.row, 2) == kind), one, many)
    held = []
    for col, row in state.tiles():
        vals = [f"{k}:{v}" for k, v in enumerate(lock_values(state, col, row)) if v]
        if vals:
            held.append(((col, row), " ".join(vals)))
    out += _group(held, "locks of tile", "locks of tiles")
    shown = set()
    for c in stalled:
        img = c.resident if c.resident is not None and c.pc is not None and c.pc < c.image.code_at else c.image
        if img is None or c.pc is None or (img.name, c.pc) in shown or len(shown) >= _DISASSEMBLE:
            continue
        shown.add((img.name, c.pc))
        try:
            out += [f"core ({c.col}, {c.row}) at PC {c.pc:#x} ({img.name}):",
                    *_disassembly(img, c.pc)]
        except Exception as e:  # noqa: BLE001 (no toolchain: no disassembly)
            out.append(f"(no disassembly: {e!r})")
    return "\n".join(out)


# --- saving and the DispatchError -------------------------------------------------------------------------------------


def save(state: State, designs: Sequence[Design], *, note: str) -> str:
    """Keep ``state`` and its designs in the cache (``hangs/``; the last ``KEEP``); returns the file's path."""
    from . import cache

    d = cache.toolchain_dir("hangs")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.npz")
    meta = json.dumps({"note": note, "designs": [asdict(x) for x in designs]})
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        if state.dense:
            np.savez_compressed(f, dump=state.dump, meta=meta)
        else:
            rows = np.array([(*k, v) for k, v in state._regs.items()], np.uint32).reshape(-1, 4)
            np.savez_compressed(f, registers=rows, meta=meta)
    os.replace(tmp, path)
    for old in sorted(glob.glob(os.path.join(d, "*.npz")))[:-KEEP]:
        with contextlib.suppress(OSError):
            os.remove(old)
    return path


def read(read_word: Callable[[int, int, int], int], *, columns: int, rows: int = ROWS) -> State:
    """The registers a hang's wait reads (``npu_regs.hang_registers``), read now with ``read_word(col, row, address)``
    (``OverlayDevice.read_word``): a design's rest state to hold a hang's report against, or a long dispatch's state
    while it runs (register reads leave it alone)."""
    kinds = npu_regs.hang_registers()
    return State(registers=np.array([(c, r, a, read_word(c, r, a) & 0xFFFFFFFF) for c in range(columns)
                                     for r in range(rows) for a in kinds[min(r, 2)]], np.uint32))


def _buffer_words(state: State, designs: Sequence[Design], name: str, n: int | None) -> list[str]:
    """The words of buffer ``name`` (its linker script's, ``Image.buffers``) on every core that places it, from a
    dump: a core address 0x70000 + x is its own data memory's x, 0x40000 / 0x50000 / 0x60000 + x the south / west /
    north tile's."""
    out = []
    for core in cores(state, designs):
        span = next(((a, b) for a, b, k in core.image.buffers if k == name), None) if core.image else None
        if span is None:
            continue
        side, at = divmod(span[0], 0x10000)
        if side not in _SIDES:
            continue
        dc, dr = _SIDES[side]
        count = (span[1] - span[0]) // 4 if n is None else n
        w = state.words(core.col + dc, core.row + dr, at, count)
        if w is not None:
            out.append(f"core ({core.col}, {core.row}) {name} at {span[0]:#x} (tile ({core.col + dc}, {core.row + dr}) "
                       f"{at:#x}): " + " ".join(f"{int(x):08x}" for x in w))
    return out


def load(path: str) -> tuple[State, list[Design], str]:
    """A saved state (``save``), its designs and its note."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        state = State(dump=z["dump"]) if "dump" in z.files else State(registers=z["registers"])
    return state, [Design.of(d) for d in meta["designs"]], meta["note"]


def annotate(e: BaseException, designs: Sequence[Design] | Callable[[], Sequence[Design]]) -> None:
    """Add a hung dispatch's array state (``report``, saved: ``save``) to its DispatchError, or why it has none. Once
    per error (the first caller's designs); never raises: a note failing would mask the error."""
    note = getattr(e, "dump_note", "")
    if not note or getattr(e, "_coredump_noted", False):
        return
    try:
        e._coredump_noted = True  # ty: ignore[missing-attribute]  # (this function's own mark on the error)
        state = State.of(e)
        if state is None:
            e.add_note(f"array state: {note}")
            return
        ds = list(designs() if callable(designs) else designs)
        text = report(state, ds, note=note)
        try:
            text += f"\n(saved: python -m artlite.coredump {save(state, ds, note=note)})"
        except OSError as x:
            text += f"\n(not saved: {x})"
        e.add_note(text)
    except Exception as x:  # noqa: BLE001 (the dispatch's error is the one to see)
        e.add_note(f"(no array state report: {x!r})")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m artlite.coredump",
                                 description="Report a hung dispatch's saved array state (artlite.coredump.save).")
    ap.add_argument("file", help="a saved state (the DispatchError's note names it)")
    ap.add_argument("--design", action="append", default=[], metavar="BUILD",
                    help="a build (its name, or its directory) to name addresses by (besides the saved ones)")
    ap.add_argument("--words", metavar="COL,ROW,ADDR[,N]",
                    help="print N words (default 16) of a tile from ADDR (a dump's: memories and registers)")
    ap.add_argument("--buffer", metavar="NAME[,N]",
                    help="print a design buffer's words (its first N) on every core that places it (a dump's)")
    a = ap.parse_args(argv)
    state, designs, note = load(a.file)
    for where in a.design:
        build = Build.at(where)
        if build is None:
            ap.error(f"{where}: no build")
        designs.append(Design(build))
    if a.buffer:
        name, *n = a.buffer.split(",")
        lines = _buffer_words(state, designs, name, int(n[0], 0) if n else None)
        print("\n".join(lines) if lines else f"no core places {name}, or the state holds registers, not a dump")
        return 0 if lines else 1
    if a.words:
        col, row, addr, *n = (int(v, 0) for v in a.words.split(","))
        w = state.words(col, row, addr, n[0] if n else 16)
        if w is None:
            print("the state holds registers, not a dump: " +
                  ", ".join(f"{k[2]:#x}={v:#x}" for k, v in state._regs.items() if k[:2] == (col, row)))
            return 1
        for k in range(0, len(w), 4):
            print(f"{addr + 4 * k:#07x}: " + " ".join(f"{int(x):08x}" for x in w[k:k + 4]))
        return 0
    print(report(state, designs, note=note))
    return 0


if __name__ == "__main__":
    sys.exit(main())

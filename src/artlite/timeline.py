"""The firmware's timeline of the overlays' dispatches: where a step's time goes, by the code that built it.

    python -m artlite.timeline [options] -- COMMAND [ARGS ...]

runs COMMAND (an installed console script such as ``artlite-cli``, a Python file, or ``-m module``) in this process with
the overlays' sequencers instrumented, and prints a table per kind of dispatch at its end. Production code knows
nothing of it: ``install`` wraps methods of ``overlay.Sequence``, ``vision.seq.Seq``, ``dit.device.Dispatch``,
``txn.Txn``, ``overlay.Transaction`` / ``Streamed`` and ``overlay.OverlayDevice`` while a ``Timeline`` is active, and
puts them back at its end. The vision overlay's networks are built in the process, as at a cold load: their cached
states and programs (``vision.state``, ``vision.program.ProgramStore``) are neither read nor written, and a
``Program``'s words keep their kind through ``resolved``'s copy.

**Segments and classes.** A dispatch's transaction is cut into segments: for ``overlay.Sequence`` (the decode overlays)
at every ``sync``, for the vision overlay after every op (``Seq.op``), for the DiT overlay after every op of its
``Dispatch`` (``gemm`` / ``attn`` / ``vattn`` / ``conv``). A segment is named by the code that starts it, found on the
stack: the innermost caller outside the sequencer's own modules, with its first argument that is a string or a
(layer, name) phase, and for a decode sync the count of syncs so far in that call (``MoeTransfers.build#2``,
``Attn256Overlay.gemv_phase(gdn_out)#0``); for an op, that caller (a lambda's: the function that made it) with its
string argument and the op kind (``gemm(l.l2.v):gemm``), and a DiT op's shape, as one loop may issue all of a step's
ops (``_program:gemm 3072x9216``: a GEMM's K x N; a convolution's channels, kernel and level). A decode phase's sync
waits for its producers before its own inputs and outputs are issued, so a segment named after a phase holds that
phase's work. The segments of one name form a class.

**The timeline.** Each class of a transaction has a tile module's counters (a core module's, then a core tile's memory
module's; the modules ``--cores`` / ``--pc`` / ``--calls`` / ``--counters`` use are left out; past them the last is
shared, "(other)"): the transaction writes the module's user events into its Event_Generate register at the segment's
start, after its operations are issued (a decode segment's, before the sync's waits) and at its end, and the counters
count the cycles from start to end (the segment), from start to issued (the firmware issuing its operations; the rest is
the sync's wait) and the starts. The first segment of a class in a dispatch writes its counters' control words and
zeroes them, so a dispatch's counters hold its own counts: they are read right after it ends (``OverlayDevice.dispatch``
/ ``wait``), before any other dispatch of the process, with no read before it. A dispatch whose start counts differ from
its segments' (another hardware context ran between the end and the read, or the array was reset) is discarded and
counted. The reads (about three registers per class, ~20 us each) and the parsing of a transaction's words at its first
dispatch slow the host between dispatches, not the dispatches. The timeline is the firmware's: a segment ends when the
firmware passed its last wait. A DiT op waits by polling a channel's status (``DitSeq._poll``) until one of its pushes
completes: at a fence, which waits for every drain so far, and before a push onto a full queue. A vision op waits until
an earlier op is complete (``Seq.complete``). Such a wait belongs to the op it waits for, as a decode sync's wait
belongs to its producers. It becomes a segment of that op's class (its "wait"), and the open op's issue goes on after
it. An op's row thus holds its issue and the waits for its work; a wait for the op's own work (a vision op's own push
token, its outputs' DDR sync) stays in its issue.

**Bytes.** Each segment's bytes are the shim tasks it pushes, read from the transaction's words after each dispatch (each
push's chain of BDs as the step patched them, its repeats), and the tasks the array pushes itself: a fill without a
packet header of at most ``CONTROL_BYTES`` whose bytes in DRAM, read after the dispatch, decode as control packets to
the column's shim (the MoE routing's expert slabs, ``decode.route``; on an expert pool the array pushes that fill too,
``moe.mailbox``) adds the tasks those packets push. A segment's port time is its read bytes at ``--rate``; its time over
that is what the bytes do not explain. Bytes are priced where they are pushed, which is often before the segment whose
cores read them: a column-major weight run (one task a column for several phases), a phase's weights queued before its
sync, the expert slabs pushed with the routing. The dispatch's total is exact; a class's "over" is read beside the
classes around it.

**The cores** (``--cores`` / ``--pc`` / ``--calls`` / ``--counters``, each on the core rows it names, in the columns
``--cols``): their core modules count lock, stream and memory stalls and all cycles, cycles in PC ranges, calls of
functions, or any event pairs (the profiling skill's syntax: ``33:34,26:26``; ``m:`` the memory module's), over every
dispatch or, with ``--gate``, only in the segments of the classes it names. ``--shim STREAM``: every shim's two
counters on that stream's channel's stall levels. PC ranges and calls name functions of the build being run (its core
ELFs and code pages, by the device that dispatches the transaction): a range that lies in a code page where another page
of that core also has code is refused (the hardware counts whatever code the slot holds).

The rules for reading the numbers (stall attribution, pages, clocks): aie-kernel-perf-optimization
``reference/measuring.md``.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import runpy
import statistics
import sys
import types
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import numpy as np

from . import coredump, npu_regs, overlay, txn
from .npu_regs import CORE, MEM, SHIM, CounterModule

START, END, ISSUED = 0, 1, 2  # (a module's user events, by index)
MHZ = 1810.0  # the array clock in every power mode on Strix Halo (``artlite-probe``)
RATE = 56.8  # GB/s: Strix Halo's DRAM read rate over 16 shim channels (``artlite-probe``)
CONTROL_BYTES = 4096  # (a fill at most this long without a packet header may carry control packets)
CORE_ROWS = (2, 3, 4, 5)
_HERE = os.path.dirname(os.path.abspath(__file__))
# (the sequencers' own modules: a segment is named by the innermost caller outside them)
_INFRA = {os.path.join(_HERE, *p) for p in (("overlay.py",), ("timeline.py",), ("txn.py",), ("vision", "seq.py"),
                                             ("vision", "device.py"), ("vision", "builder.py"), ("dit", "seq.py"),
                                             ("dit", "device.py"))}
_THIS = os.path.abspath(__file__)
_SHIM_BD_END = txn.SHIM_BD0 + txn.SHIM_BDS * txn.BD_BYTES
_SHIM_QUEUES = {reg: (d, ch) for d in (txn.S2MM, txn.MM2S) for ch, reg in enumerate(txn.QUEUE[d])}


# --- counters ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """A tile module whose counters time one class: a core module counts the segments' cycles, their issue cycles and
    their starts; a memory module (2 counters) the cycles and the starts."""

    module: CounterModule
    col: int
    row: int

    @property
    def issue(self) -> bool:
        return self.module.max_counters >= 3

    def pairs(self) -> list[tuple[int, int]]:
        u = self.module.user_events
        return [(u[START], u[END]), (u[START], u[ISSUED]), (u[START], u[START])] if self.issue else \
            [(u[START], u[END]), (u[START], u[START])]

    def setup(self, t: txn.Txn) -> None:
        """Its counters' control words, the counters zeroed."""
        pairs = self.pairs()
        for reg, word in self.module.ctrl_writes(pairs):
            t.write32(txn.tile_address(self.col, self.row, reg), word)
        for i in range(len(pairs)):
            t.write32(txn.tile_address(self.col, self.row, self.module.address(i)), 0)

    def mark(self, t: txn.Txn, which: int) -> int:
        return t.write32(txn.tile_address(self.col, self.row, self.module.event_generate), self.module.user_events[which])

    def read(self, dev: overlay.OverlayDevice) -> tuple[int, int, int]:
        """(cycles, issue cycles, starts); a memory module's issue cycles -1."""
        v = [dev.read_word(self.col, self.row, self.module.address(i)) for i in range(len(self.pairs()))]
        return (v[0], v[1], v[2]) if self.issue else (v[0], -1, v[1])


@dataclass(frozen=True)
class CoreCounters:
    """What the counters of one core row count (``--cores`` / ``--pc`` / ``--calls`` / ``--counters``): per tile
    module the (start, stop) pairs, the PC event registers' addresses per column (ranges or entries), the counters'
    labels."""

    mode: str  # "stalls" | "pc" | "calls" | "counters"
    pairs: dict[str, list[tuple[int, int]]]  # module name -> pairs
    labels: list[str]
    pc: tuple[str, ...] = ()  # the functions or ranges as given ("pc" / "calls")

    def counters(self) -> list[tuple[CounterModule, int]]:
        return [(npu_regs.MODULES[m], i) for m, p in self.pairs.items() for i in range(len(p))]


def _core_modes(args: argparse.Namespace) -> dict[int, CoreCounters]:
    """The core rows' counters the options ask for."""
    from .profiling import parse_counter_specs

    lock, stream, mem, true = (npu_regs.EVENT_LOCK_STALL, npu_regs.EVENT_STREAM_STALL, npu_regs.EVENT_MEMORY_STALL,
                               npu_regs.EVENT_TRUE)
    rows: dict[int, CoreCounters] = {}

    def add(row: int, c: CoreCounters) -> None:
        if row not in CORE_ROWS:
            raise ValueError(f"core row {row}: the core rows are {CORE_ROWS}")
        if row in rows:
            raise ValueError(f"core row {row}: given to --{rows[row].mode} and --{c.mode}")
        rows[row] = c

    for spec in args.pc:
        row, _, what = spec.partition(":")
        names = tuple(w for w in what.split(",") if w)
        if not 1 <= len(names) <= 2:
            raise ValueError(f"--pc {spec}: ROW:RANGE[,RANGE] (a function name or a hex range 0xA-0xB)")
        r0, r1 = npu_regs.EVENT_PC_RANGE
        add(int(row), CoreCounters("pc", {"core": [(r0, r0), (r1, r1), (lock, lock), (true, true)]},
                                   [f"in {names[0]}", f"in {names[1]}" if len(names) > 1 else "-", "lock stall",
                                    "all"], names))
    for spec in args.calls:
        row, _, what = spec.partition(":")
        names = tuple(w for w in what.split(",") if w)
        if not 1 <= len(names) <= 4:
            raise ValueError(f"--calls {spec}: ROW:FUNCTION[,FUNCTION] (1 to 4)")
        add(int(row), CoreCounters("calls", {"core": [(e, e) for e in npu_regs.EVENT_PC[:len(names)]]},
                                   [f"calls {n}" for n in names], names))
    for spec in args.counters:
        row, _, what = spec.partition(":")
        specs = parse_counter_specs(what)
        if any(s.module not in ("core", "mem") for s in specs):
            raise ValueError(f"--counters {spec}: a core tile's modules only (core, m:)")
        pairs: dict[str, list[tuple[int, int]]] = {}
        for s in specs:
            pairs.setdefault(s.module, []).append((s.start, s.stop))
        add(int(row), CoreCounters("counters", pairs, [f"{m}:{a}:{b}" for m, p in pairs.items() for a, b in p]))
    for row in args.cores or ():
        add(row, CoreCounters("stalls", {"core": [(lock, lock), (stream, stream), (mem, mem), (true, true)]},
                              ["lock stall", "stream stall", "memory stall", "all"]))
    return rows


# --- functions of a build ---------------------------------------------------------------------------------------------


def _match(functions: list[tuple[int, int, str, str | None]], name: str) -> list[tuple[int, int, str, str | None]]:
    """The functions (start, end, name, code page) a name means: its short (demangled) name or mangled name exactly,
    else the ones whose short name contains it."""
    exact = [f for f in functions if name in (f[2], coredump.short_name(f[2]))]
    return exact or [f for f in functions if name in coredump.short_name(f[2])]


def resolve(found: coredump.Programs, col: int, row: int, spec: str) -> tuple[int, int, str]:
    """[start, end) of a core's code (``found``: its design's programs) that ``spec`` names (a function of the build, or a hex range ``0xA-0xB``) and how
    the report names it. A function in a code page where another page of the core holds code too is refused."""
    if spec.startswith("0x"):
        a, _, b = spec.partition("-")
        return int(a, 16), int(b, 16), spec
    images: list[tuple[str | None, coredump.Image]] = []
    for dev in found.devices(col, row):
        if (img := found.core(dev, col, row)) is not None:
            images.append((None, img))
    pages = found.design.pages_of(col, row)
    page_imgs = {n: img for n in pages.names if (img := found.page(pages, n))} if pages is not None else {}
    images += list(page_imgs.items())
    functions = [(s, e, n, page) for page, img in images for s, e, n in img.functions  # (a page's ELF lists the
                 if page is None or img.code_at <= s < img.code_at + len(img.code)]  # resident code's functions too)
    matches = set(_match(functions, spec))
    if len(matches) != 1:
        names = ", ".join(sorted(coredump.short_name(f[2]) for f in matches))
        what = "no function" if not matches else f"{len(matches)} functions ({names[:200]})"
        raise ValueError(f"{spec!r}: {what} of core ({col}, {row}) in {found.design.build.name}")
    start, end, name, page = matches.pop()
    if page is not None:
        shared = [n for n, img in page_imgs.items() if n != page and img.code_at < end
                  and start < img.code_at + len(img.code)]
        if shared:
            raise ValueError(f"{spec!r} lies in code page {page}'s [{start:#x}, {end:#x}), which pages "
                             f"{', '.join(shared)} of core ({col}, {row}) share: the counters would count those too. "
                             "Count it in a build whose other pages' entries are emptied (their code ends before it), or "
                             "give a hex range past their code")
    return start, end, coredump.short_name(name)


# --- segments ---------------------------------------------------------------------------------------------------------


@dataclass
class Seg:
    """A segment of a transaction: its class, the code that started it, its operations [op, end) and the one
    after which they were all issued; ``extra``: no op of its own (an op's issue past a fence, its ops' wait at one)."""

    name: str
    site: str
    op: int
    extra: bool
    issued: int = -1
    end: int = -1


def _args(f: types.FrameType) -> list[tuple[str, Any]]:
    code = f.f_code
    names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
    loc = f.f_locals
    return [(n, loc[n]) for n in names if n != "self" and n in loc]


def _site(kind: str = "") -> tuple[types.FrameType, str]:
    """The innermost frame outside the sequencers' modules and generated code (a dataclass's ``__init__``), and the
    function of the outermost frame inside them (this module's aside) that it called: its op kind (default ``kind``)."""
    f = sys._getframe(1)
    while f is not None and (f.f_code.co_filename in _INFRA or f.f_code.co_filename.startswith("<")):
        if f.f_code.co_filename in _INFRA and f.f_code.co_filename != _THIS:
            kind = f.f_code.co_name
        f = f.f_back
    return f, kind  # ty: ignore[invalid-explicit-return]  # (a frame outside: the script's at least)


def _name(f: types.FrameType, *, short: bool = False) -> str:
    """A frame's class name: its function (``short``: without its class; a lambda's, the function that made it: a
    deferred op's builder), its first string (a name: no path) or (layer, name) phase argument."""
    name = f.f_code.co_qualname.removesuffix(".<locals>.<lambda>")
    name = name.rsplit(".", 1)[-1] if short else name
    for _, v in _args(f):
        if isinstance(v, str) and "/" not in v and len(v) <= 40:
            return f"{name}({v})"
        if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int) and isinstance(v[1], str):
            return f"{name}({v[1]})"
    return name


def _shape(op: object) -> str:
    """A DiT op's shape, which tells its kinds apart where one loop issues them all: a GEMM's K x N, a convolution's
    channels, kernel and level, a group norm's channels and level ("": another op)."""
    from .dit import conv as C
    from .dit import gemm as G
    if isinstance(op, G.Gemm):
        return f"{op.K}x{op.N}"
    if isinstance(op, C.GnApply):
        return f"gn {op.cin} {op.lv.h}x{op.lv.w}"
    if isinstance(op, C.Conv):
        return f"{op.cin}>{op.cout} k{op.k}{' up' if op.up >= 0 else ''} {op.lv.h}x{op.lv.w}"
    return ""


def _device_near() -> overlay.OverlayDevice | None:
    """The overlay device of the code that creates a sequencer (``VisionDevice.seq``, ``DitDevice.seq``): the first
    argument on the stack, within 8 frames, that is one or holds one as ``dev``."""
    f = sys._getframe(2)
    for _ in range(8):
        if f is None:
            break
        code = f.f_code
        for n in code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]:
            v = f.f_locals.get(n)
            for d in (v, getattr(v, "dev", None)):
                if isinstance(d, overlay.OverlayDevice):
                    return d
        f = f.f_back
    return None


def _designs_of(dev: overlay.OverlayDevice) -> Callable[[], coredump.Design | None]:
    """The design a device runs, while it lives."""
    ref = weakref.ref(dev)
    return lambda: d.designs()[0] if (d := ref()) is not None else None


def _label(f: types.FrameType | None) -> str:
    """A transaction's kind: the function that built it, with its integer and boolean arguments."""
    if f is None:
        return "?"
    args = [f"{n}={v}" for n, v in _args(f) if isinstance(v, (bool, int)) and not isinstance(v, np.ndarray)]
    return f"{f.f_code.co_qualname}({', '.join(args)})"


class Recorder:
    """The timeline of one transaction under construction (its ``txn.Txn`` ``t``): its segments and marks."""

    def __init__(self, tl: Timeline, t: txn.Txn, *, design: Callable[[], coredump.Design | None], label: str):
        self.tl, self.t, self.design, self.label = tl, t, design, label
        self.segs: list[Seg] = []
        self.marks: set[int] = set()
        self.ready: set[Slot] = set()
        self.calls: dict[int, tuple[types.FrameType, int]] = {}  # (id(frame) -> the frame, its syncs so far)
        self.slots: dict[str, Slot] = {}  # (class -> its counters)
        self.merged: list[str] = []  # (the classes past the pool's last but one, on its last: "(other)")
        self.op: tuple[str, str] | None = None  # (an op sequencer's open op: its class and code)
        self.pushes: dict[tuple, list[tuple[str, str]]] = defaultdict(list)  # (a DiT channel's pushes: their ops)
        self.indices: dict[int, tuple[str, str]] = {}  # (a vision op's index: its class and code)
        self.counting = True  # (the cores' and shims' counters are on: ``--gate``)
        self.cores = False  # (the cores' counters are set up: ``Timeline._begin``)
        self.finished = False
        tl._begin(self)
        self.open("start", "")

    def _ops(self, fn: Callable[[], Any]) -> None:
        n0 = self.t.n_ops
        fn()
        self.marks.update(range(n0, self.t.n_ops))

    def _slot(self, name: str) -> Slot:
        """The slot of a class (a new class takes the next free one; past the last but one, the last: "(other)")."""
        if name not in self.slots:
            pool, taken = self.tl.pool, len(set(self.slots.values()))
            if taken + 1 < len(pool):
                self.slots[name] = pool[taken]
            else:
                self.merged.append(name)
                self.slots[name] = pool[-1]
        return self.slots[name]

    def open(self, name: str, site: str, *, extra: bool = False) -> None:
        """A segment of class ``name`` starts (its counters set up at its class's first segment in the transaction)."""
        slot = self._slot(name)
        on = self.tl._gated(name)
        if on != self.counting:
            self._ops(lambda: self.tl._gate(self, on))
            self.counting = on
        if slot not in self.ready:
            self._ops(lambda: slot.setup(self.t))
            self.ready.add(slot)
        self._ops(lambda: slot.mark(self.t, START))
        self.segs.append(Seg(name, site, self.t.n_ops, extra))

    def mark_issued(self) -> None:
        seg = self.segs[-1]
        if seg.issued < 0:
            slot = self.slots[seg.name]
            self._ops(lambda: slot.mark(self.t, ISSUED) if slot.issue else None)
            seg.issued = self.t.n_ops

    def close(self) -> None:
        seg = self.segs[-1]
        if seg.end >= 0:
            return
        self.mark_issued()
        seg.end = self.t.n_ops
        self._ops(lambda: self.slots[seg.name].mark(self.t, END))

    def op_start(self, name: str, site: str) -> None:
        """An op sequencer's op starts: its segment."""
        self.close()
        self.op = (name, site)
        self.open(name, site)

    def poll(self, owner: tuple[str, str] | None, orig: Callable[[], None]) -> None:
        """A wait in the open op for an op's work (a DiT poll until a channel's push completes, ``DitSeq._poll``; a
        vision op's completion, ``Seq.complete``): the wait of that op, as a decode sync's wait is its producers'
        (another op's: a segment of its class, the open op's issue going on after it; the open op's own, or an unknown
        one: the open op's issue)."""
        current = self.op or ("start", "")
        if owner is None or owner == current:
            return orig()
        self.close()
        self.open(*owner, extra=True)
        self.mark_issued()  # (no issue in it: all of it is the wait)
        orig()
        self.close()
        self.open(*current, extra=True)

    def sync_site(self) -> tuple[str, str]:
        """The class a decode sync starts (its caller's name and its count of syncs so far) and its code."""
        f, _ = _site()
        k = self.calls.get(id(f), (f, 0))[1]
        self.calls[id(f)] = (f, k + 1)
        return f"{_name(f)}#{k}", f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}"

    def op_site(self, kind: str, op: object | None) -> tuple[str, str]:
        """The class of an op (vision, DiT: its caller, its kind, a DiT op's shape) and its code."""
        f, kind = _site(kind)
        shape = _shape(op)
        return (f"{_name(f, short=True)}:{kind}{' ' + shape if shape else ''}",
                f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}")

    def finish(self) -> None:
        """The transaction's last operation: the open segment ends."""
        if not self.finished:
            self.finished = True
            if self.segs[-1].end < 0:
                self.close()
            self.calls.clear()


# --- the transactions' kinds and their dispatches ---------------------------------------------------------------------


@dataclass
class Sample:
    """One dispatch's counts: per class (cycles, issue cycles, starts), per core row and column its counters, per shim
    column its two counters, per class the [read, write] bytes the host's pushes and the array's move, the dispatch's
    duration (s)."""

    classes: dict[str, tuple[int, int, int]]
    cores: dict[int, list[list[int]]]
    shim: list[list[int]]
    host_bytes: dict[str, list[int]]
    array_bytes: dict[str, list[int]]
    seconds: float


@dataclass
class Shape:
    """A kind of transaction (the function that built it, its segments' classes in order): its classes' slots and
    counts per dispatch, the operations of each class's segments (``Layout.ops``), its dispatches' samples."""

    label: str
    names: tuple[str, ...]
    design: str
    slots: dict[str, Slot]
    starts: Counter  # slot -> segments a dispatch starts on it
    sites: dict[str, str]
    cores: bool  # (its transactions set up the core rows' counters)
    merged: list[str]  # (its classes on the slot "(other)")
    counts: Counter = field(default_factory=Counter)  # class -> its segments that are ops (``Seg.extra``'s aside)
    ops: dict[str, Counter] | None = None
    runs: int = 0
    discarded: int = 0
    samples: list[Sample] = field(default_factory=list)


@dataclass
class Push:
    """A shim task a transaction pushes: its operation, column, direction, channel, repeats, its chain's BDs (the
    indices of their 8 words in the words: the BDs are read at each dispatch, as the steps patch them)."""

    op: int
    col: int
    d: int
    ch: int
    repeat: int
    bds: list[list[int]]


class Layout:
    """The operations of one transaction of a kind (transactions of one kind may differ: a step's sub-steps): its
    segments' first operations, the timeline's own; from its first dispatch's words (``analyze``) its pushes by
    class."""

    def __init__(self, firsts: np.ndarray, marks: frozenset[int]):
        self.firsts, self.marks = firsts, marks
        self.analyzed = False

    def seg_of(self, op: int) -> int:
        """The segment that holds operation ``op``."""
        return max(0, int(np.searchsorted(self.firsts, op, side="right")) - 1)

    def analyze(self, words: np.ndarray, names: tuple[str, ...]) -> None:
        """Its pushes (their classes, BDs), its operations per class (the timeline's aside), the fills that may carry
        control packets: a fill without a packet header of at most ``CONTROL_BYTES``, pushed here or written only
        (``controls``)."""
        all_ops = txn.op_offsets(words[4:])
        assert len(all_ops) >= self.firsts[-1], "the words are not the recorded transaction's"
        self.classes = sorted(set(names))
        index = {n: i for i, n in enumerate(self.classes)}
        pushes = list(_pushes(words))
        self.push_cls = np.array([index[names[self.seg_of(p.op)]] for p in pushes], np.int64)
        self.push_read = np.array([p.d == txn.MM2S for p in pushes], bool)
        self.push_repeat = np.array([p.repeat for p in pushes], np.int64)
        self.bd_word = np.array([w[0] for p in pushes for w in p.bds], np.int64)  # (each BD's length word)
        self.bd_push = np.array([i for i, p in enumerate(pushes) for _ in p.bds], np.int64)
        self.controls = [(names[self.seg_of(p.op)], p.col, p.bds[0]) for p in pushes
                         if p.d == txn.MM2S and not words[p.bds[0][2]] & txn.BD_PACKET
                         and 4 * sum(int(words[w[0]]) for w in p.bds) * p.repeat <= CONTROL_BYTES]
        pushed = set(self.bd_word.tolist())
        self.controls += [(names[self.seg_of(op)], col, bd) for op, col, bd in _bd_writes(words)
                          if bd[0] not in pushed and not words[bd[2]] & txn.BD_PACKET
                          and 4 * int(words[bd[0]]) <= CONTROL_BYTES]
        kinds = {txn.OP_WRITE: "write", txn.OP_BLOCKWRITE: "bd", txn.OP_TCT: "tct", txn.OP_MASKPOLL: "poll"}
        ops: dict[str, Counter] = defaultdict(Counter)
        for i, (_, op) in enumerate(all_ops):
            if i not in self.marks:
                ops[names[self.seg_of(i)]][kinds.get(op, "other")] += 1
        self.ops = dict(ops)
        self.analyzed = True

    def host_bytes(self, words: np.ndarray) -> dict[str, list[int]]:
        """Per class the [read, write] bytes its pushes move, from the BDs in the words as they are now."""
        per_push = 4 * np.bincount(self.bd_push, np.asarray(words)[self.bd_word].astype(np.float64),
                                   len(self.push_cls)) * self.push_repeat
        n = len(self.classes)
        rd = np.bincount(self.push_cls, np.where(self.push_read, per_push, 0), n)
        wr = np.bincount(self.push_cls, np.where(self.push_read, 0, per_push), n)
        return {c: [int(rd[i]), int(wr[i])] for i, c in enumerate(self.classes) if rd[i] or wr[i]}


def _pushes(words: np.ndarray) -> Iterator[Push]:
    """The shim tasks a transaction pushes, their chains as the words link them."""
    w = np.ascontiguousarray(words, np.uint32).tolist()
    at: dict[tuple[int, int], list[int]] = {}  # ((column, BD) -> its words' indices in the words, -1: not written)
    for i, (p, op) in enumerate(txn.op_offsets(words[4:])):
        p += 4
        if op != txn.OP_BLOCKWRITE and op != txn.OP_WRITE:
            continue
        addr = w[p + 2]
        col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
        if row != 0:
            continue
        if op == txn.OP_WRITE and reg in _SHIM_QUEUES:
            d, ch = _SHIM_QUEUES[reg]
            push = w[p + 4]
            bd, bds, seen = push & 0xF, [], set()
            while bd is not None and (col, bd) in at and bd not in seen:
                seen.add(bd)
                b = list(at[(col, bd)])  # (a copy: a later write of the BD moves its words)
                bds.append(b)
                w7 = w[b[7]] if b[7] >= 0 else 0
                bd = (w7 >> 27) & 0xF if w7 & txn.BD_USE_NEXT else None
            if bds and all(b[0] >= 0 and b[1] >= 0 and b[2] >= 0 for b in bds):
                yield Push(i, col, d, ch, ((push >> 16) & 0xFF) + 1, bds)
            continue
        n = (w[p + 3] >> 2) - 4 if op == txn.OP_BLOCKWRITE else 1
        for j in range(n):
            r = reg + 4 * j
            if txn.SHIM_BD0 <= r < _SHIM_BD_END:
                bd, k = divmod(r - txn.SHIM_BD0, txn.BD_BYTES)
                at.setdefault((col, bd), [-1] * 8)[k // 4] = p + 4 + j


def _bd_writes(words: np.ndarray) -> Iterator[tuple[int, int, list[int]]]:
    """The shim BDs a transaction writes whole: (operation, column, their 8 words' indices)."""
    for i, (p, op) in enumerate(txn.op_offsets(words[4:])):
        if op == txn.OP_BLOCKWRITE:
            addr = int(words[p + 6])
            bd, at = divmod((addr & 0xFFFFF) - txn.SHIM_BD0, txn.BD_BYTES)
            if (addr >> 20) & 0x1F == 0 and 0 <= bd < txn.SHIM_BDS and at == 0 and words[p + 7] >> 2 >= 12:
                yield i, addr >> 25, list(range(p + 8, p + 16))


def _chain(bds: dict[tuple[int, int], list[int]], push: int) -> int:
    """A push's bytes (its chain's lengths times its repeats), from column 0's BDs' words."""
    bd, repeat = push & 0xF, ((push >> 16) & 0xFF) + 1
    nbytes, seen = 0, set()
    while bd is not None and bd not in seen:
        seen.add(bd)
        w = bds.get((0, bd), [0] * 8)
        nbytes += 4 * w[0]
        bd = (w[7] >> 27) & 0xF if w[7] & txn.BD_USE_NEXT else None
    return nbytes * repeat


def control_pushes(words: Sequence[int]) -> list[tuple[int, int, int]] | None:
    """The tasks that control packets push on their shim (direction, channel, bytes), or None where the words are not
    a run of writes to the shim's registers (each packet: a stream header, a control header of odd parity, 1 - 4 words;
    zero words end the run)."""
    bds: dict[tuple[int, int], list[int]] = {}
    out, i, n = [], 0, len(words)
    while i + 1 < n:
        h, c = int(words[i]), int(words[i + 1])
        if h == 0 and c == 0:
            break
        if h.bit_count() % 2 == 0 or c.bit_count() % 2 == 0 or (c >> 22) & 0xFF:
            return None
        k, addr = ((c >> 20) & 3) + 1, c & 0xFFFFF
        if i + 2 + k > n or not 0x14000 <= addr < 0x20000:
            return None
        for j in range(k):
            r, v = addr + 4 * j, int(words[i + 2 + j])
            if txn.SHIM_BD0 <= r < _SHIM_BD_END:
                bd, w = divmod(r - txn.SHIM_BD0, txn.BD_BYTES)
                bds.setdefault((0, bd), [0] * 8)[w // 4] = v
            elif r in _SHIM_QUEUES:
                out.append((*_SHIM_QUEUES[r], _chain(bds, v)))
        i += 2 + k
    return out


# --- the session ------------------------------------------------------------------------------------------------------


class Timeline:
    """An instrumented process (``install`` / ``uninstall``, or a ``with`` block): the classes' slots, the kinds of
    transactions built, their dispatches' samples (``report``). ``args``: ``parser``'s options."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.cols = tuple(args.cols)
        self.rows = _core_modes(args)
        if self.rows and not self.cols:
            raise ValueError("--cols: no columns")
        self.gate = [g for g in args.gate.split(",") if g] if args.gate else []
        self.shim_stream = args.shim
        used = {(m.name, c, r) for r, cc in self.rows.items() for m, _ in cc.counters() for c in self.cols}
        self.pool = [Slot(CORE, c, r) for c in range(8) for r in CORE_ROWS if ("core", c, r) not in used]
        self.pool += [Slot(MEM, c, r) for c in range(8) for r in CORE_ROWS if ("mem", c, r) not in used]
        self.shapes: dict[tuple, Shape] = {}
        # id(words) -> the words (weakly: a transaction's words are its buffer's view), their kind and layout
        self._words: dict[int, tuple[weakref.ref[np.ndarray], Shape, Layout]] = {}
        self._layouts: dict[tuple[bytes, int], Layout] = {}
        self._pc: dict[tuple[str, int, int, str], tuple[int, int, str]] = {}
        self.devices: weakref.WeakSet[overlay.OverlayDevice] = weakref.WeakSet()
        self._last_dev: Callable[[], overlay.OverlayDevice | None] = lambda: None
        self._recorders: weakref.WeakKeyDictionary[txn.Txn, Recorder] = weakref.WeakKeyDictionary()
        # (an overlay transaction built from registered words: their kind and layout)
        self._links: weakref.WeakKeyDictionary[object, tuple[Shape, Layout]] = weakref.WeakKeyDictionary()
        self.shim_pairs: list[tuple[int, int]] = []
        self.errors: dict[str, str] = {}  # (design -> why its cores are not counted)
        self._saved: list[tuple[object, str, object]] = []

    # -- instrumentation
    def __enter__(self) -> Self:
        self.install()
        return self

    def __exit__(self, *exc: object) -> None:
        self.uninstall()

    def _patch(self, owner: object, name: str, make: Callable[[Callable], Callable]) -> None:
        orig = owner.__dict__[name]
        self._saved.append((owner, name, orig))
        setattr(owner, name, make(orig))

    def install(self) -> None:
        tl = self
        S = overlay.Sequence

        def seq_init(orig: Callable) -> Callable:
            def init(self: Any, op: Any, **kw: Any) -> None:
                orig(self, op, **kw)
                Recorder(tl, self.txn, design=lambda: tl._design_of(op), label=_label(_site()[0]))
            return init

        def seq_sync(orig: Callable) -> Callable:
            def sync(self: Any, fills: bool = False) -> None:
                rec = tl._recorders.get(self.txn)
                if rec is None:
                    return orig(self, fills)
                rec.mark_issued()
                orig(self, fills)
                rec.close()
                if not fills:
                    rec.open(*rec.sync_site())
            return sync

        self._patch(S, "__init__", seq_init)
        self._patch(S, "sync", seq_sync)
        self._patch(S, "part", lambda orig: lambda self, pieces, key, issue, *rows: issue())  # (each phase's own sync)

        def words(orig: Callable) -> Callable:
            def w(self: txn.Txn) -> np.ndarray:
                rec = tl._recorders.get(self)
                if rec is not None:
                    rec.finish()
                out = orig(self)
                if rec is not None:
                    tl._built(rec, out)
                return out
            return w

        self._patch(txn.Txn, "words", words)

        def ops_seq(owner: type, methods: tuple[str, ...], seq_of: Callable[[Any], Any]) -> None:
            """An op sequencer: its segments start at each op, its waits for an op's work are that op's
            (``Recorder.poll``)."""
            def init(orig: Callable) -> Callable:
                def f(self: Any, *a: Any, **kw: Any) -> None:
                    orig(self, *a, **kw)
                    s, dev = seq_of(self), _device_near()
                    design = _designs_of(dev) if dev is not None else tl._last_design
                    Recorder(tl, s.t, design=design, label=_label(_site()[0]))
                return f

            def op(orig: Callable, kind: str) -> Callable:
                def f(self: Any, *a: Any, **kw: Any) -> Any:
                    rec = tl._recorders.get(seq_of(self).t)
                    if rec is not None and not rec.finished:
                        rec.op_start(*rec.op_site(kind, a[0] if a else None))
                    out = orig(self, *a, **kw)
                    if rec is not None and isinstance(out, int) and rec.op is not None:
                        rec.indices[out] = rec.op  # (a vision op's index)
                    return out
                return f

            self._patch(owner, "__init__", init)
            for m in methods:
                if m in owner.__dict__:
                    self._patch(owner, m, lambda orig, m=m: op(orig, m))

        from .dit import device as ddev
        from .dit import seq as dseq
        from .vision import program as vprogram
        from .vision import seq as vseq
        from .vision import shell as vshell
        ops_seq(vseq.Seq, ("op",), lambda s: s)
        ops_seq(ddev.Dispatch, ("gemm", "attn", "vattn", "conv"), lambda d: d.s)
        self._patch(ddev.Dispatch, "REPLAY", lambda orig: False)  # (each op's own pushes and polls)

        def complete(orig: Callable) -> Callable:
            def f(self: Any, u: int) -> None:
                rec = tl._recorders.get(self.t)
                if rec is None or rec.finished or u < self.frontier:
                    return orig(self, u)
                rec.poll(rec.indices.get(u), lambda: orig(self, u))
            return f

        self._patch(vseq.Seq, "complete", complete)

        def pushed(orig: Callable) -> Callable:
            def f(self: Any, key: tuple) -> tuple:
                out = orig(self, key)
                rec = tl._recorders.get(self.t)
                if rec is not None:
                    rec.pushes[key].append(rec.op or ("start", ""))
                return out
            return f

        def poll(orig: Callable) -> Callable:
            def f(self: Any, key: tuple, mask: int) -> None:
                rec = tl._recorders.get(self.t)
                if rec is None or rec.finished:
                    return orig(self, key, mask)
                q, ops = self._q[key], rec.pushes[key]
                last = q.n - dseq.UNPROVEN[mask] - 1  # (the push it waits for: a channel completes in order)
                rec.poll(ops[last] if q.done <= last < len(ops) else None, lambda: orig(self, key, mask))
            return f

        self._patch(dseq.DitSeq, "_pushed", pushed)
        self._patch(dseq.DitSeq, "_poll", poll)
        # (the vision networks built here, not restored: the cached states' and programs' transactions carry no
        # timeline, and these must not reach the cache)
        self._patch(vshell, "load_state", lambda orig: lambda *a, **kw: None)
        self._patch(vshell, "save_state", lambda orig: lambda *a, **kw: None)
        self._patch(vprogram.ProgramStore, "save", lambda orig: lambda *a, **kw: None)
        self._patch(vprogram.ProgramStore, "restore", lambda orig: lambda *a, **kw: None)

        def resolved(orig: Callable) -> Callable:
            def f(self: Any, *a: Any, **kw: Any) -> np.ndarray:
                out = orig(self, *a, **kw)
                hit = tl._words.get(id(self.words))
                if hit is not None and hit[0]() is self.words:  # (the copy with the device's addresses: its kind)
                    tl._register(out, *hit[1:])
                return out
            return f

        self._patch(vprogram.Program, "resolved", resolved)

        def tr_init(orig: Callable) -> Callable:
            def f(self: Any, *a: Any, **kw: Any) -> None:
                words = a[-1] if a else kw["words"]
                orig(self, *a, **kw)
                hit = tl._words.get(id(words))
                if hit is not None and hit[0]() is words:
                    tl._links[self] = hit[1:]
                    tl._register(self.words, *hit[1:])
            return f

        self._patch(overlay.Transaction, "__init__", tr_init)
        self._patch(overlay.Streamed, "__init__", tr_init)

        def dev_init(orig: Callable) -> Callable:
            def f(self: Any, *a: Any, **kw: Any) -> None:
                orig(self, *a, **kw)
                tl.devices.add(self)
                tl._last_dev = weakref.ref(self)
            return f

        def dispatch(orig: Callable) -> Callable:
            def f(self: Any, transaction: Any) -> None:
                orig(self, transaction)
                tl._collect(self, transaction)
            return f

        def wait(orig: Callable) -> Callable:
            def f(self: Any) -> None:
                transaction = self._submitted[0] if self._submitted is not None else None
                orig(self)
                if transaction is not None:
                    tl._collect(self, transaction)
            return f

        self._patch(overlay.OverlayDevice, "__init__", dev_init)
        self._patch(overlay.OverlayDevice, "dispatch", dispatch)
        self._patch(overlay.OverlayDevice, "wait", wait)

    def uninstall(self) -> None:
        for owner, name, orig in reversed(self._saved):
            setattr(owner, name, orig)
        self._saved.clear()

    # -- building
    def _gated(self, name: str) -> bool:
        return not self.gate or any(fnmatch.fnmatchcase(name, g) for g in self.gate)

    def _gate(self, rec: Recorder, on: bool) -> None:
        """The cores' and shims' counters on (their control words) or off (zero)."""
        t = rec.t
        for r, cc in self.rows.items() if rec.cores else ():
            for m, pairs in cc.pairs.items():
                for reg, word in npu_regs.MODULES[m].ctrl_writes(pairs):
                    for c in self.cols:
                        t.write32(txn.tile_address(c, r, reg), word if on else 0)
        if self.shim_pairs:
            for reg, word in SHIM.ctrl_writes(self.shim_pairs):
                for c in range(8):
                    t.write32(txn.tile_address(c, 0, reg), word if on else 0)

    def _begin(self, rec: Recorder) -> None:
        """A transaction's start: the cores' and shims' counters set up and zeroed (the PC events at the functions of
        the build that runs it: where they are not found, its cores count nothing), off where ``--gate`` names other
        classes."""
        self._recorders[rec.t] = rec
        t, n0 = rec.t, rec.t.n_ops
        if self.rows:
            design = rec.design()
            try:
                writes = self._core_writes(design)
                rec.cores = True
            except ValueError as e:
                key = design.build.name if design is not None else "?"
                if key not in self.errors:
                    print(f"timeline: {key}: its cores count nothing: {e}", file=sys.stderr)
                self.errors[key] = str(e)
                writes = []
            for addr, value in writes:
                t.write32(addr, value)
        if self.shim_stream is not None:
            self.shim_pairs = self.shim_pairs or self._shim_events()
            for c in range(8):
                for i in range(2):
                    t.write32(txn.tile_address(c, 0, SHIM.address(i)), 0)
        rec.counting = self._gated("start")
        self._gate(rec, rec.counting)
        rec.marks.update(range(n0, t.n_ops))

    def _core_writes(self, design: coredump.Design | None) -> list[tuple[int, int]]:
        """(address, value): the core rows' counters zeroed, their PC events at the functions they name in
        ``design``."""
        out = []
        specs = [(c, r, spec) for r, cc in self.rows.items() for c in self.cols for spec in cc.pc]
        if specs:
            if design is None:
                raise ValueError("the transaction's design is not known")
            name = design.build.name
            new = [key for key in specs if (name, *key) not in self._pc]
            if new:
                with coredump.programs([design]) as found:
                    for key in new:
                        if not found:
                            raise ValueError(f"{design.build.path} is gone")
                        self._pc[name, *key] = resolve(found[0], *key)
        for r, cc in self.rows.items():
            for c in self.cols:
                out += [(txn.tile_address(c, r, m.address(i)), 0) for m, i in cc.counters()]
                for i, spec in enumerate(cc.pc):
                    start, end, _ = self._pc[name, c, r, spec]
                    if cc.mode == "pc":  # (end - 1: the range's last byte, below 0x4000 either way)
                        lo, hi = npu_regs.PC_EVENTS[2 * i:2 * i + 2]
                        out += [(txn.tile_address(c, r, lo), start | npu_regs.PC_VALID),
                                (txn.tile_address(c, r, hi), (end - 1) | npu_regs.PC_VALID)]
                    else:
                        out.append((txn.tile_address(c, r, npu_regs.PC_EVENTS[i]), start | npu_regs.PC_VALID))
        return out

    def _shim_events(self) -> list[tuple[int, int]]:
        """The shim events of ``--shim``'s channel: a stream's (the overlay's ``ENDPOINTS``) or ``mm2s0`` .. ``s2mm1``."""
        s = self.shim_stream.lower()
        if s[:4] in ("mm2s", "s2mm") and s[4:].isdigit():
            key = (txn.MM2S if s[:4] == "mm2s" else txn.S2MM, int(s[4:]))
        else:
            dev = self._last_dev()
            eps = getattr(getattr(dev, "op", None), "ENDPOINTS", {})
            if self.shim_stream not in eps:
                raise ValueError(f"--shim {self.shim_stream}: not a stream of the overlay ({', '.join(eps)}) "
                                 "nor mm2s0 .. s2mm1")
            key = eps[self.shim_stream]
        a, b = npu_regs.SHIM_CHANNEL_STALLS[key]
        return [(a, a), (b, b)]

    def _design_of(self, op: Any) -> coredump.Design | None:
        """The design an overlay operator's device runs (with its code pages)."""
        dev = next((d for d in self.devices if d.op is op), None)
        if dev is not None:
            return dev.designs()[0]
        prog = op.program
        return coredump.Design(prog.build) if prog is not None else None

    def _last_design(self) -> coredump.Design | None:
        dev = self._last_dev()
        return dev.designs()[0] if dev is not None else None

    def _built(self, rec: Recorder, words: np.ndarray) -> None:
        """A transaction's words: its kind (merged with an equal one built before) and its layout (shared with an equal
        one)."""
        names = tuple(s.name for s in rec.segs)
        design = rec.design()
        dname = design.build.name if design is not None else "?"
        key = (rec.label, names, dname)
        shape = self.shapes.get(key)
        if shape is None:
            shape = Shape(rec.label, names, dname, {n: rec.slots[n] for n in names},
                          Counter(rec.slots[n] for n in names), {s.name: s.site for s in rec.segs}, rec.cores,
                          list(rec.merged), Counter(s.name for s in rec.segs if not s.extra))
            self.shapes[key] = shape
        firsts = np.array([s.op for s in rec.segs], np.int64)
        layout = self._layouts.setdefault((firsts.tobytes(), len(words)), Layout(firsts, frozenset(rec.marks)))
        self._register(words, shape, layout)

    def _register(self, words: np.ndarray, shape: Shape, layout: Layout) -> None:
        """Remember the kind of the words (until they are freed: holding them would hold their buffer)."""
        k = id(words)
        self._words[k] = (weakref.ref(words, lambda _: self._words.pop(k, None)), shape, layout)

    # -- dispatches
    def _collect(self, dev: overlay.OverlayDevice, transaction: Any) -> None:
        """Read the counters of a dispatch that ended (one of a known kind)."""
        link = self._links.get(transaction)
        if link is None:
            return
        shape, layout = link
        shape.runs += 1
        design = dev.designs()[0].build.name
        reads = {slot: slot.read(dev) for slot in shape.starts}
        if any(reads[slot][2] != n for slot, n in shape.starts.items()) or design != shape.design:
            shape.discarded += 1
            return
        classes = {n: reads[s] for n, s in shape.slots.items()}
        cores = {r: [[dev.read_word(c, r, m.address(i)) for m, i in cc.counters()] for c in self.cols]
                 for r, cc in self.rows.items()} if shape.cores else {}
        shim = [[dev.read_word(c, 0, SHIM.address(i)) for i in range(2)] for c in range(8)] \
            if self.shim_stream is not None else []
        words = np.asarray(transaction.words)
        if not layout.analyzed:
            layout.analyze(words, shape.names)
        if shape.ops is None:
            shape.ops = layout.ops
        array: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        if layout.controls:
            spans = self._buffers(dev)
            for cls, _, bd in layout.controls:
                addr = int(words[bd[1]]) | (int(words[bd[2]]) & 0xFFFF) << 32
                w = self._read(dev, spans, addr, 4 * int(words[bd[0]]))
                for d, _, n in (control_pushes(w) or []) if w is not None else []:
                    array[cls][0 if d == txn.MM2S else 1] += n
        shape.samples.append(Sample(classes, cores, shim, layout.host_bytes(words), dict(array),
                                    transaction.durations[-1]))

    @staticmethod
    def _buffers(dev: overlay.OverlayDevice) -> list[tuple[int, int, str]]:
        return sorted((dev.address(name, own=True), buf.size, name) for name, buf in dev.buffers.items())

    @staticmethod
    def _read(dev: overlay.OverlayDevice, spans: list[tuple[int, int, str]], addr: int, nbytes: int
              ) -> np.ndarray | None:
        for base, size, name in spans:
            if base <= addr and addr + nbytes <= base + size:
                off = addr - base
                dev.fetch(name, off, nbytes, own=True)
                return dev.view(name, own=True)[off:off + nbytes].view(np.uint32)
        return None

    # -- the report
    def summary(self) -> list[dict]:
        """Per kind of dispatch with samples, the medians (the busiest kinds first)."""
        mhz, rate = self.args.mhz, self.args.rate
        ms = lambda cycles: cycles / (mhz * 1e3)
        out: list[dict[str, Any]] = []
        for shape in self.shapes.values():
            kind = {"label": shape.label, "design": shape.design, "segments": sum(shape.counts.values()),
                    "dispatches": shape.runs}
            if not shape.samples:
                if shape.discarded:
                    out.append(kind | {"discarded": shape.discarded, "classes": []})
                continue
            sm = shape.samples[self.args.skip:] or shape.samples  # (the first ones where later ones remain)
            seconds = statistics.median(s.seconds for s in sm)
            classes: list[dict[str, Any]] = []
            for name in dict.fromkeys(shape.names):
                v = np.median(np.array([s.classes[name] for s in sm], np.float64), 0)
                nseg = shape.names.count(name)
                n = shape.counts[name] or nseg
                shared = shape.starts[shape.slots[name]] != nseg
                host = np.median(np.array([s.host_bytes.get(name, [0, 0]) for s in sm], np.float64), 0)
                arr = np.median(np.array([s.array_bytes.get(name, [0, 0]) for s in sm], np.float64), 0)
                rd, wr = host[0] + arr[0], host[1] + arr[1]
                total = ms(v[0])
                port = rd / (rate * 1e6)
                ops = (shape.ops or {}).get(name, Counter())
                classes.append({
                    "class": name, "n": n, "ms": None if shared else total,
                    "us_each": None if shared else 1e3 * total / n,
                    "issue_us": None if shared or v[1] < 0 else 1e3 * ms(v[1]) / n,
                    "wait_us": None if shared or v[1] < 0 else 1e3 * (total - ms(v[1])) / n,
                    "read_mb": rd / 1e6, "write_mb": wr / 1e6, "array_read_mb": arr[0] / 1e6, "port_ms": port,
                    "over_ms": None if shared else total - port,
                    "ops_each": {k: ops.get(k, 0) / n for k in ("bd", "write", "tct", "poll", "other")},
                    "site": shape.sites.get(name, ""), "shared_slot": shared,
                })
            entry: dict[str, Any] = kind | {
                "samples": len(sm), "skipped": len(shape.samples) - len(sm),
                "discarded": shape.discarded, "dispatch_ms": 1e3 * seconds, "mhz": mhz, "rate_gbs": rate,
                "classes": classes, "shared_slot": shape.merged,
            }
            total_cycles = mhz * 1e3 * sum(c["ms"] for c in classes if c["ms"] is not None)
            entry["sum_ms"] = ms(total_cycles)
            entry["read_mb"] = sum(c["read_mb"] for c in classes)
            entry["array_read_mb"] = sum(c["array_read_mb"] for c in classes)
            entry["port_ms"] = sum(c["port_ms"] for c in classes)
            entry["implied_mhz"] = total_cycles / seconds / 1e6 if seconds else None
            if shape.cores:
                entry["cores"] = {}
                for r, cc in self.rows.items():
                    d = np.median(np.array([s.cores[r] for s in sm], np.float64), 0)  # (cols, counters)
                    entry["cores"][r] = {"mode": cc.mode, "labels": cc.labels, "cols": list(self.cols),
                                         "values": d.tolist(), "functions": self._functions(shape.design, r, cc)}
            if self.shim_stream is not None:
                entry["shim"] = {"stream": self.shim_stream,
                                 "values": np.median(np.array([s.shim for s in sm], np.float64), 0).tolist()}
            out.append(entry)
        built = Counter()  # (a builder's kinds of other segments, numbered in the order they were built)
        for e in out:
            built[e["label"], e["design"]] += 1
            e["variant"] = built[e["label"], e["design"]]
        for e in out:
            e["variants"] = built[e["label"], e["design"]]
        out.sort(key=lambda e: -e.get("dispatch_ms", 0) * e.get("samples", 0))
        return out

    def _functions(self, design: str, row: int, cc: CoreCounters) -> list[str]:
        """The PC ranges or entries a row's counters counted, as resolved (per column)."""
        out = []
        for spec in cc.pc:
            hits = {v for (d, c, r, s), v in self._pc.items() if d == design and r == row and s == spec}
            out += [f"{n} [{a:#x}, {b:#x})" for a, b, n in sorted(hits)]
        return out

    def report(self, out: Any) -> None:
        """Print the summary's busiest kinds (``--top``; one builder's kinds numbered in the order they were built, with
        their segments) to ``out``, and write it as JSON (``--json``)."""
        mhz = self.args.mhz
        summary = self.summary()
        if self.args.json:
            with open(self.args.json, "w") as f:
                json.dump({"kinds": summary}, f, indent=1)
        if not summary:
            print("timeline: no dispatch of an instrumented transaction", file=out)
            return
        for e in summary[:self.args.top or None]:
            label = e["label"]
            if e["variants"] > 1:
                label += f" [{e['variant']} of {e['variants']}: {e['segments']} segments]"
            print(f"\n{label} on {e['design']}: {e['dispatches']} dispatches, {e.get('samples', 0)} timed "
                  f"({e.get('skipped', 0)} skipped, {e['discarded']} discarded)", file=out)
            if e["design"] in self.errors:
                print(f"  its cores counted nothing: {self.errors[e['design']]}", file=out)
            if not e["classes"]:
                print("  every dispatch discarded: the counters lost their starts (another hardware context ran "
                      "before the read, or the array was reset)", file=out)
                continue
            print(f"  dispatch {e['dispatch_ms']:.3f} ms median, sum of the classes {e['sum_ms']:.3f} ms at {mhz:.0f} "
                  f"MHz (the dispatch's time implies >= {e['implied_mhz']:.0f} MHz)", file=out)
            print(f"  reads {e['read_mb']:.2f} MB ({e['array_read_mb']:.2f} pushed by the array): {e['port_ms']:.3f} ms "
                  f"at {e['rate_gbs']} GB/s, the dispatch {e['dispatch_ms'] - e['port_ms']:.3f} ms over it", file=out)
            cw = min(48, max(34, *(len(c["class"]) for c in e["classes"])))
            print(f"  {'class':{cw}s} {'n':>4s} {'ms':>8s} {'us each':>8s} {'issue':>7s} {'wait':>7s} {'read MB':>8s} "
                  f"{'write MB':>8s} {'port ms':>8s} {'over ms':>8s} {'bd':>5s} {'write':>5s} {'tct':>5s} {'poll':>5s}",
                  file=out)
            f = lambda v, w, p: f"{v:{w}.{p}f}" if v is not None else f"{'-':>{w}s}"
            for c in e["classes"]:
                o = c["ops_each"]
                print(f"  {c['class'][:cw]:{cw}s} {c['n']:4d} {f(c['ms'], 8, 3)} {f(c['us_each'], 8, 1)} "
                      f"{f(c['issue_us'], 7, 1)} {f(c['wait_us'], 7, 1)} {c['read_mb']:8.2f} {c['write_mb']:8.2f} "
                      f"{c['port_ms']:8.3f} {f(c['over_ms'], 8, 3)} {o['bd']:5.1f} {o['write']:5.1f} {o['tct']:5.1f} "
                      f"{o['poll']:5.1f}", file=out)
            if e["shared_slot"]:
                print(f"  (-: past the {len(self.pool) - 1} slots, {len(e['shared_slot'])} classes share the slot "
                      "(other))", file=out)
            for r, d in e.get("cores", {}).items():
                vals = np.array(d["values"])
                mean = vals.mean(0)
                what = "; ".join(d["functions"])
                if d["mode"] == "calls":
                    line = ", ".join(f"{lb} {v:.0f}" for lb, v in zip(d["labels"], mean, strict=False))
                else:
                    line = ", ".join(f"{lb} {v / (mhz * 1e3):.3f} ms" for lb, v in zip(d["labels"], mean, strict=False))
                if d["mode"] == "stalls":
                    line += f"; busy {(mean[3] - mean[0] - mean[1]) / (mhz * 1e3):.3f} ms"
                print(f"  row {r} ({d['mode']}{': ' + what if what else ''}), mean of columns {d['cols']}: {line}",
                      file=out)
                for k, lb in enumerate(d["labels"]):
                    unit = 1.0 if d["mode"] == "calls" else 1 / (mhz * 1e3)
                    print(f"    {lb:24s} per column " + " ".join(f"{v * unit:8.3f}" for v in vals[:, k]), file=out)
            if "shim" in e:
                v = np.array(e["shim"]["values"]) / (mhz * 1e3)
                print(f"  shim {e['shim']['stream']} per column ms: starved {np.round(v[:, 0], 3).tolist()}, "
                      f"backpressured {np.round(v[:, 1], 3).tolist()}", file=out)
        rest = len(summary) - (self.args.top or len(summary))
        if rest > 0:
            print(f"\n({rest} more kinds of dispatch: --top 0 prints them all)", file=out)


# --- the command ------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m artlite.timeline", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="example: python -m artlite.timeline --cores 3,4 -- artlite-cli -m "
                                       "<org>/<repo>/<file>.gguf -p 'Hello' -n 64")
    ints = lambda s: [int(x) for x in s.split(",") if x]
    p.add_argument("--skip", type=int, default=2,
                   help="the first dispatches of each kind left out where later ones remain (default 2)")
    p.add_argument("--top", type=int, default=3, help="kinds of dispatch printed, the busiest first (0: all)")
    p.add_argument("--json", default="", help="the summary of every kind as JSON")
    p.add_argument("--mhz", type=float, default=MHZ, help=f"the array clock (default {MHZ:.0f})")
    p.add_argument("--rate", type=float, default=RATE, help=f"the DRAM read rate in GB/s (default {RATE})")
    p.add_argument("--cols", type=ints, default=[4, 5, 6, 7], help="the columns whose cores the core rows count")
    p.add_argument("--cores", type=ints, default=None, help="core rows whose stalls to count (e.g. 2,3,4,5)")
    p.add_argument("--pc", action="append", default=[], help="ROW:RANGE[,RANGE]: cycles in a function or 0xA-0xB")
    p.add_argument("--calls", action="append", default=[], help="ROW:FUNCTION[,...] (up to 4): calls of each")
    p.add_argument("--counters", action="append", default=[], help="ROW:PAIRS: event pairs (33:34,26:26,m:77:77)")
    p.add_argument("--gate", default="", help="CLASS[,CLASS]: the cores' and shims' counters count in these only")
    p.add_argument("--shim", default=None, help="STREAM (A, X, C, D) or mm2s0 .. s2mm1: the shims' stall counters")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS]")
    return p


def run(command: Sequence[str]) -> int:
    """Run a console script, a Python file or ``-m module`` in this process; its exit status."""
    from importlib.metadata import entry_points

    argv = list(command)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("timeline: no command (python -m artlite.timeline [options] -- COMMAND [ARGS])")
    try:
        if argv[0] == "-m":
            sys.argv = argv[1:]
            runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
        elif argv[0].endswith(".py"):
            sys.argv = argv
            runpy.run_path(argv[0], run_name="__main__")
        else:
            eps = entry_points(group="console_scripts", name=os.path.basename(argv[0]))
            if not eps:
                raise SystemExit(f"timeline: {argv[0]}: not a console script, a .py file or -m module")
            sys.argv = argv
            rc = next(iter(eps)).load()()
            return rc if isinstance(rc, int) else 0
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    tl = Timeline(args)
    with tl:
        try:
            rc = run(args.command)
        finally:
            tl.report(sys.stderr if args.json == "-" else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main())

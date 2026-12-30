"""The data model of an array design: plain dataclasses, serialized as JSON (a design's text: its cache key, the text its
kernels are renamed in).

One model carries a design through every stage; each stage fills in more of it:

- **split** (the front end's output, ``artlite.iron``): per tile the buffers and locks a design declares itself, FIFO
  *pools* with their *segments*, the pools' DMA and core *ends*, the *routes* between ends, the DMA chains a design
  writes by hand, the cores' control code (``Core.body``, a small AST) and the runtime sequence.
- **symbols** (``lower.lower``): pools, ends and routes are gone: every DMA channel is a ``Chain`` of ``Bd``s with locks,
  every connection a ``Flow`` or ``PacketFlow`` between numbered channels, every core end a ``Port`` (its buffers and
  locks), every end the runtime sequence has tasks for a ``TaskEnd``.
- **addresses** (``alloc.assign``, ``route.route``): buffers have addresses, locks and BDs have ids, tiles have
  ``Switchbox``es.

Everything refers to everything else by name (a buffer, a lock, an end) or by tile (column, row). Units: a memory
offset, length or stride counts elements of the buffer's type unless a field says bytes.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, dataclass_transform, override

Tile = tuple[int, int]  # (column, row): row 0 shim, 1 memory tile, 2..5 cores
Channel = tuple[Tile, str, int]  # (tile, port, index): a stream's end; ports: PORTS
PORTS = ("Core", "DMA", "FIFO", "South", "West", "North", "East", "Trace", "TileControl")
S2MM, MM2S = "S2MM", "MM2S"

BITS = {"i1": 1, "i8": 8, "ui8": 8, "si8": 8, "i16": 16, "ui16": 16, "i32": 32, "ui32": 32, "i64": 64, "bf16": 16,
        "f16": 16, "f32": 32, "index": 32}

NODES: dict[str, type[Any]] = {}


@dataclass_transform()
def node[T](cls: type[T]) -> type[T]:
    """A dataclass of the model (known to ``dumps`` / ``loads`` by its name)."""
    dataclass(cls)
    NODES[cls.__name__] = cls
    return cls


@dataclass(frozen=True)
class MemType:
    """A buffer's type: its shape and element type (``BITS``' names)."""

    shape: tuple[int, ...]
    dtype: str

    @override
    def __str__(self) -> str:
        return "x".join(map(str, (*self.shape, self.dtype)))

    @property
    def elements(self) -> int:
        return math.prod(self.shape)

    @property
    def item_bytes(self) -> int:
        return BITS[self.dtype] // 8

    @property
    def nbytes(self) -> int:
        return self.elements * BITS[self.dtype] // 8


NODES["MemType"] = MemType


# --- memory, locks, FIFOs ---------------------------------------------------------------------------------------------


@node
class Buffer:
    name: str
    tile: Tile
    type: MemType
    address: int | None = None  # bytes in the tile's memory (0 .. 64 KB of a core, 512 KB of a memory tile)
    bank: int | None = None
    init: int | list[int] | None = None  # initial contents: a splat value, or the elements in row-major order
    kind: str = ""  # "": the design's or a FIFO's; "core_data" / "bank_reserved": the kernels' static data


@node
class Lock:
    name: str
    tile: Tile
    init: int = 0
    id: int | None = None


@node
class Segment:
    """A part of a pool's object that fills and drains on its own."""

    name: str
    offset: int
    size: int
    produce: str | None = None  # (locks the design gave it itself)
    consume: str | None = None


@node
class Pool:
    """The objects of one end of a FIFO in one tile's memory."""

    name: str
    tile: Tile
    type: MemType  # an object's
    depth: int
    fifo: str
    segments: list[Segment] = field(default_factory=list)
    buffers: list[str] | None = None  # one per object where the design declared them
    contiguous: bool = False  # one buffer holds all objects side by side, walked by a BD's iteration
    repeat: int | None = None  # times each object is read


@node
class DmaEnd:
    """A pool's DMA end: ``fill`` (S2MM writes it) or ``drain`` (MM2S reads it)."""

    name: str
    tile: Tile
    role: str
    pool: str
    fifo: str
    segments: list[str] | None = None  # (None: all)
    walks: list[list[tuple[int, int]]] | None = None  # per segment (size, stride) pairs, outermost first
    pads: list[list[tuple[int, int]]] | None = None  # per segment (before, after) pairs, outermost first
    channel: int | None = None


@node
class CoreEnd:
    """A pool's core end: the core ``tile`` ``fill``s or ``drain``s objects of ``pool`` (maybe a neighbour's memory)."""

    name: str
    tile: Tile
    role: str
    pool: str


@node
class RouteEnd:
    """A DMA channel's stream end that no pool backs: a shim's, or one whose chains or tasks the design writes itself."""

    name: str
    tile: Tile
    channel: int | None = None


@node
class Route:
    """A stream from one end to one or several. ``packet``: packet-switched, under this id."""

    source: str
    dests: list[str]
    packet: int | None = None


# --- streams ----------------------------------------------------------------------------------------------------------


@node
class Flow:
    """A circuit-switched stream (one per destination)."""

    source: Channel
    dest: Channel


@node
class PacketFlow:
    id: int
    source: Channel
    dests: list[Channel]
    keep_header: bool = False
    priority: bool = False


type Connection = tuple[str, int, str, int]  # (source port, index, destination port, index)
type Masters = tuple[str, int, list[tuple[int, int]], bool]  # (destination port, index, its (arbiter, msel)s, header kept)
type Rules = tuple[str, int, list[tuple[int, int, int, int]]]  # (source port, index, (mask, value, arbiter, msel) per slot)


@node
class Switchbox:
    """A tile's stream switch (``mux``: a shim tile's shim mux)."""

    tile: Tile
    mux: bool = False
    connects: list[Connection] = field(default_factory=list)
    masters: list[Masters] = field(default_factory=list)
    rules: list[Rules] = field(default_factory=list)


# --- DMA --------------------------------------------------------------------------------------------------------------


@node
class Bd:
    """A buffer descriptor of a chain in a core's or a memory tile's DMA."""

    buffer: str
    offset: int
    length: int
    walk: list[tuple[int, int]] | None = None  # (size, stride), outermost first
    pad: list[tuple[int, int]] | None = None  # (before, after), outermost first
    acquire: tuple[str, int, bool] | None = None  # (lock, value, True: greater or equal; False: equal)
    release: tuple[str, int] | None = None
    next: int | None = None  # index in the chain
    packet: tuple[int, int] | None = None  # (type, id)
    iteration: tuple[int, int, int] | None = None  # (size, stride, current)
    id: int | None = None


@node
class Chain:
    """A DMA channel's program, started with the array's configuration."""

    tile: Tile
    dir: str
    channel: int | str  # (a number, or the name of a ``RouteEnd``)
    bds: list[Bd] = field(default_factory=list)
    repeat: int = 0


@node
class TaskEnd:
    """The DMA channel behind an end the runtime sequence has tasks for."""

    name: str
    tile: Tile
    dir: str
    channel: int


# --- cores ------------------------------------------------------------------------------------------------------------
# A value is an int constant, "%name" (a statement's result) or "@name" (a buffer).


@node
class For:
    var: str
    start: int | str
    stop: int | str
    step: int | str
    body: list[Statement]
    unroll: bool = True  # False: the compiler keeps it rolled
    hardware: bool = False  # a zero-overhead loop where the compiler can (else a branch: smaller, a few cycles more)


@node
class Forever:
    body: list[Statement]


@node
class If:
    cond: str
    then: list[Statement]
    orelse: list[Statement] = field(default_factory=list)


@node
class Call:
    function: str
    args: list[int | str]


@node
class Acquire:
    """The core waits until it holds as many objects of the FIFO end ``end`` as ``objects`` names (those it holds
    already are the first of them)."""

    end: str
    objects: list[str]


@node
class Release:
    end: str
    count: int = 1


@node
class Let:
    """``var`` = ``op``(``args``), on i32 (``cores.OPERATIONS``), or ``load`` (buffer, index)."""

    var: str
    op: str
    args: list[int | str]


@node
class ReadParam:
    var: str
    param: str


@node
class UseLock:
    """A lock a core takes or gives itself (action: acquire, release)."""

    lock: str
    action: str
    value: int = 1


type Statement = For | Forever | If | Call | Acquire | Release | Let | ReadParam | UseLock


def statements(body: list[Statement]) -> Iterator[Statement]:
    """Every statement of a core's body, a parent before its children."""
    for s in body:
        yield s
        for block in (s.then, s.orelse) if isinstance(s, If) else (s.body,) if isinstance(s, For | Forever) else ():
            yield from statements(block)


@node
class Core:
    tile: Tile
    body: list[Statement]
    stack: int = 1024
    compact: bool = False  # its control code as small as possible (it is resident: room for code pages)


@node
class Port:
    """A core end after lowering: its pool's buffers in turn, the lock it takes and the one it gives."""

    name: str
    tile: Tile
    buffers: list[str]
    acquire: str
    release: str


# --- the runtime sequence ---------------------------------------------------------------------------------------------


@node
class SeqBd:
    """A BD the runtime sequence writes: of a shim DMA (``arg``: the sequence argument it reads or writes) or of a
    memory tile's (``buffer``). ``packet``: the (type, id) of the header its stream starts with."""

    arg: int | None
    buffer: str | None
    type: MemType
    offset: int
    length: int
    sizes: list[int] | None = None  # outermost first (a shim's fourth is the BD's iteration: a step per run of its task)
    strides: list[int] | None = None
    offset_param: str | None = None
    length_param: str | None = None
    length_unit: int | None = None
    packet: tuple[int, int] | None = None
    iteration: tuple[int, int, int] | None = None
    acquire: tuple[str, int, bool] | None = None
    release: tuple[str, int] | None = None
    next: int | None = None


@node
class Configure:
    """A task of the DMA channel of ``end``: its chain of BDs, run ``repeat`` more times; ``token``: it can be awaited."""

    id: int
    end: str
    bds: list[SeqBd]
    token: bool = False
    repeat: int = 0


@node
class Start:
    """``repeat_param``: the parameter that says how often the task runs again (at most its ``repeat``)."""

    id: int
    repeat_param: str | None = None


@node
class Await:
    id: int


@node
class Free:
    id: int


@node
class Write32:
    address: int
    value: int
    column: int | None = None
    row: int | None = None


@node
class MaskWrite32:
    address: int
    value: int
    mask: int
    column: int | None = None
    row: int | None = None


@node
class Sync:
    """Wait for a task-complete token of a DMA channel (``Await`` for a task the sequence did not configure)."""

    tile: Tile
    dir: str
    channel: int


@node
class MaskPoll:
    address: int
    value: int
    mask: int
    column: int | None = None
    row: int | None = None


@node
class SyncParams:
    """The parameters' values reach the cores and the BDs that read them here."""


# (what ``SyncParams`` becomes in the symbols stage)


@node
class CreateScratchpad:
    size: int


@node
class WriteBuffer:
    """A word of a core's buffer written by the control program."""

    buffer: str
    offset: int  # (bytes)
    value: int


@node
class AddFromScratchpad:
    """A word of a core's buffer += the parameter ``index``'s value (the firmware's UPDATE operation)."""

    buffer: str
    offset: int  # (bytes)
    index: int


@node
class SetLock:
    lock: str
    value: int


type Op = (Configure | Start | Await | Free | Write32 | MaskWrite32 | Sync | MaskPoll | SyncParams | CreateScratchpad
           | WriteBuffer | AddFromScratchpad | SetLock)


@node
class Sequence:
    name: str
    args: list[MemType]
    body: list[Op]


# --- devices ----------------------------------------------------------------------------------------------------------


type JointBound = tuple[str, int, int]  # (an offset's parameter, step, most): offset + step * length <= most


@node
class Param:
    """A scratchpad parameter: a value the host writes before each run."""

    name: str
    type: str = "i32"
    kind: str = ""  # "core" (read by cores, or a BD's length), "addr" (a BD's offset), "repeat" (a task's repeat count)
    index: int | None = None
    min: int | None = None
    max: int | None = None
    multiple: int | None = None  # (an offset's values are multiples of it: a BD's address counts words)
    joint: list[JointBound] = field(default_factory=list)  # a length's, for the BDs with an offset parameter too


@node
class Device:
    name: str
    tiles: list[Tile] = field(default_factory=list)
    buffers: list[Buffer] = field(default_factory=list)
    locks: list[Lock] = field(default_factory=list)
    pools: list[Pool] = field(default_factory=list)
    dma_ends: list[DmaEnd] = field(default_factory=list)
    core_ends: list[CoreEnd] = field(default_factory=list)
    route_ends: list[RouteEnd] = field(default_factory=list)
    routes: list[Route] = field(default_factory=list)
    flows: list[Flow] = field(default_factory=list)
    packet_flows: list[PacketFlow] = field(default_factory=list)
    chains: list[Chain] = field(default_factory=list)
    task_ends: list[TaskEnd] = field(default_factory=list)
    functions: dict[str, list[MemType | str]] = field(default_factory=dict)  # the kernels' argument types (a scalar's: its
    # name)
    cores: list[Core] = field(default_factory=list)
    ports: list[Port] = field(default_factory=list)
    sequences: list[Sequence] = field(default_factory=list)
    shared_receivers: bool = False  # packet streams of different destinations may share a link (the design keeps them
    # from meeting there: ``route``)
    switchboxes: list[Switchbox] = field(default_factory=list)


@node
class Entry:
    """A library's or a fused program's run: ``args``: (main's argument, byte offset) per argument of the sequence."""

    device: str
    sequence: str
    args: list[tuple[int, int]]


@node
class Main:
    """The control program of a fused ELF. ``library``: the array is configured for every entry (else only where the
    device changes); ``expand``: by an array reset and the configuration's writes (else by the firmware, from the device's
    PDI)."""

    args: list[int]  # (bytes of each argument)
    entries: list[Entry]
    library: bool = True
    expand: bool = True


@node
class Module:
    devices: list[Device] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    main: Main | None = None


# --- text -------------------------------------------------------------------------------------------------------------

_DEFAULTS = {name: {f.name: f.default if f.default is not dataclasses.MISSING else f.default_factory()
                    if f.default_factory is not dataclasses.MISSING else dataclasses.MISSING
                    for f in dataclasses.fields(cls)} for name, cls in NODES.items()}


def _plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x):
        name = type(x).__name__
        if name == "MemType":
            return str(x)
        out: dict[str, Any] = {"_": name}
        for k, d in _DEFAULTS[name].items():
            v = getattr(x, k)
            if d is dataclasses.MISSING or v != d:
                out[k] = _plain(v)
        return out
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


_LISTS = {(name, f.name) for name, cls in NODES.items() for f in dataclasses.fields(cls) if "list" in str(f.type).split("[")[0]}
_TYPE_FIELDS = {("Buffer", "type"), ("Pool", "type"), ("SeqBd", "type")}


def _type(s: str) -> MemType | str:
    m = re.fullmatch(r"((?:\d+x)+)(\w+)", s)
    return s if m is None else MemType(tuple(int(n) for n in m[1][:-1].split("x")), m[2])


def _tuples(x: Any) -> Any:
    return tuple(_tuples(v) for v in x) if isinstance(x, list) else x


def _node(x: dict[str, Any]) -> Any:
    name = x["_"]
    kw: dict[str, Any] = {}
    for k, v in x.items():
        if k == "_":
            continue
        if (name, k) in _TYPE_FIELDS:
            v = _type(v)
        elif name == "Sequence" and k == "args":
            v = [_type(t) for t in v]
        elif name == "Device" and k == "functions":
            v = {f: [_type(t) for t in ts] for f, ts in v.items()}
        elif isinstance(v, dict):
            v = _node(v)
        elif isinstance(v, list) and (name, k) in _LISTS:
            v = [_node(e) if isinstance(e, dict) else _tuples(e) for e in v]  # (what a list field holds: tuples)
        else:
            v = _tuples(v)
        kw[k] = v
    return NODES[name](**kw)


def dumps(m: Any, *, indent: int | None = None) -> str:
    return json.dumps(_plain(m), indent=indent, separators=(",", ":") if indent is None else None)


def loads(text: str) -> Module:
    m = _node(json.loads(text))
    if not isinstance(m, Module):
        raise TypeError(f"the text of a {type(m).__name__}, not of a design")
    return m


def equal(a: Any, b: Any) -> bool:
    """Whether two parts of a model are the same (tuples and lists alike)."""
    return bool(_plain(a) == _plain(b))


def diff(a: Any, b: Any, *, where: str = "", limit: int = 20) -> list[str]:
    """Where two parts of a model differ, at most ``limit`` places."""
    out: list[str] = []

    def go(x: Any, y: Any, at: str) -> None:
        if len(out) >= limit or x == y:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in dict.fromkeys((*x, *y)):
                go(x.get(k), y.get(k), f"{at}.{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (p, q) in enumerate(zip(x, y)):
                name = p.get("name") if isinstance(p, dict) else None
                go(p, q, f"{at}[{name or i}]")
        else:
            out.append(f"{at}: {str(x)[:200]} | {str(y)[:200]}")

    go(_plain(a), _plain(b), where)
    return out

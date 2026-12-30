"""The AIE2P array's registers: the one place that knows their addresses (tile registers, then performance counters).

Tile registers (``TileMap``: ``CORE_TILE``, ``MEM_TILE``, ``SHIM_TILE``, ``tile_map(row)``): where a tile kind's locks,
DMA BD file, DMA channels and their status (``DmaStatus``), program and data memory, core control and stream switch
ports are, and the fields of a BD's lock word (``BdLocks``) that the program assembler and ``artlite.coredump`` read.
The shim's DMA channel control, its queues and the other words of its BDs are ``txn``'s. A core's state
(``CORE_STATUS``, ``CORE_PC``) and what a long dispatch's wait reads (``hang_registers``). ``tests/test_npu_regs.py``
compares every constant here with aie-rt's register map. Offsets are within a tile (``txn.tile_address`` adds
its column and row).

Performance counters:

The map is aie-rt's (aie-codegen's) ``xaie2pgbl_params.h``, not AM029's (Versal's layout: its core offsets differ, its
memtile and shim have 6 counters). A counter module has up to 4 counters; a start / stop control register serves two of
them, and the counters' value registers follow each other 4 bytes apart. Reading an address past a module's counters (no
register there, e.g. 0x91030) wedges the hardware context: ``CounterModule.address`` refuses such an index.

- ``CORE``: a core tile's core module (4 counters), ``MEM``: its memory module (the 64 KB data memory with locks and
  DMAs, 2 counters), ``MEMTILE``: the memory tile's module (row 1, 4), ``SHIM``: the shim tile's PL module (row 0, 2).
- ``PC_EVENTS``: a core's four instruction addresses whose execution raises the events ``EVENT_PC`` (a counter of one
  counts the calls of the function that starts there), and pairs of which bound the ranges of ``EVENT_PC_RANGE``.
- A module's ``event_generate`` register raises the event written to it, such as one of its ``user_events``: a
  transaction's write there is a timestamp on that module's counters (``artlite.timeline``).
- ``window_counter_writes``: the control writes of the event0 / event1 windows of a kernel (``event0()`` /
  ``event1()``) that the timing builds of the prefill and MoE operators program.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

SHIM_ROW = 0  # the tile rows of the NPU's array (the compute rows follow the memory tile's)
MEMTILE_ROW = 1

EVENT_TRUE = 1  # (a core event that is always on: a counter between two of them counts all cycles)
EVENT_INSTR_0 = 33  # the kernel's event0()
EVENT_INSTR_1 = 34  # event1()
EVENT_LOCK_STALL = 26  # (core module)
EVENT_MEMORY_STALL = 23
EVENT_STREAM_STALL = 24
EVENT_ACTIVE = 28  # (the core enabled and not done: running or stalled)
EVENT_PC = (16, 17, 18, 19)  # PC_0..3: the core reaches the instruction at its PC_EVENTS register's address (pulses)
EVENT_PC_RANGE = (20, 21)  # PC_RANGE_0_1, PC_RANGE_2_3: the core's PC between PC_EVENTS 0 and 1, 2 and 3 (levels)
# a shim channel's stall levels (shim module events) by (direction, channel), direction 0 S2MM, 1 MM2S (``txn``'s): an
# MM2S channel's memory starvation (it waits for DRAM) and stream backpressure (the array takes no words); an S2MM
# channel's stream starvation (no words come) and memory backpressure (DRAM takes none)
SHIM_CHANNEL_STALLS = {(0, 0): (30, 34), (0, 1): (31, 35), (1, 0): (36, 32), (1, 1): (37, 33)}


# --- tile registers ---------------------------------------------------------------------------------------------------

LOCK_STRIDE = 16  # a lock's value register: 16 B apart
BD_STRIDE = 32  # a DMA BD: 8 words
CORE_CONTROL_RESET = 0x2  # (a core's control register after a reset: Reset set, Enable clear; AM025)
SWITCH_ENABLE, SWITCH_PACKET = 1 << 31, 1 << 30  # a stream switch port configuration's enable and packet-mode bits


class BdLocks(NamedTuple):
    """The lock fields of a DMA BD (its acquire and release): ``acq_value`` signed, ``rel_value`` 0: no release."""

    valid: bool
    acq_enable: bool
    acq_id: int
    acq_value: int
    rel_id: int
    rel_value: int


class _LockWord(NamedTuple):
    """Where a BD's lock fields are: its word, and the least significant bits of each (ids: width, values: 7 bits)."""

    word: int
    valid: int
    acq_enable: int
    acq_id_width: int
    acq_value: int
    rel_id: int
    rel_value: int


@dataclass(frozen=True, kw_only=True)
class TileMap:
    """The registers of one tile kind (a row's: ``tile_map``), those that all kinds have; ranges are [first register,
    end)."""

    name: str
    locks: tuple[int, int]  # lock value registers, ``LOCK_STRIDE`` apart
    own_locks: range  # the ids a BD's lock fields give this tile's own locks (a memory tile's: 64-127)
    bds: tuple[int, int]  # the DMA BD file, ``BD_STRIDE`` a BD
    start_bd_mask: int  # the BD id bits of a channel's start queue
    dma: tuple[int, int]  # the DMA channel registers, 8 B a channel: control, start queue (S2MM, then MM2S)
    s2mm_channels: int
    masters: tuple[int, int]  # the stream switch's master and slave port configurations, one word a port
    slaves: tuple[int, int]
    slot0: int  # the slave slots: 4 words a slave port, in the ports' order
    tile_ctrl_master: int  # its master TileControl
    north0_master: int  # its master North 0
    lock_word: _LockWord
    dma_status: tuple[int, int]  # the first S2MM and the first MM2S channel's status register, 4 B apart

    @property
    def status_registers(self) -> tuple[int, ...]:
        """The DMA channels' status registers (``DmaStatus``), S2MM first, in ``channel_ctrl``'s order."""
        s2mm = self.s2mm_channels
        return tuple(self.dma_status[0] + 4 * i for i in range(s2mm)) + \
            tuple(self.dma_status[1] + 4 * i for i in range(len(self.channel_ctrl) - s2mm))

    @property
    def channel_ctrl(self) -> tuple[int, ...]:
        """The DMA channel control registers (Reset: bit 1), S2MM first; the start queue is 4 above each."""
        lo, hi = self.dma
        return tuple(range(lo, hi, 8))

    @property
    def ports(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The master and slave port configuration ranges (contiguous, 0 after a reset)."""
        return self.masters, self.slaves

    @property
    def n_bds(self) -> int:
        return (self.bds[1] - self.bds[0]) // BD_STRIDE

    @property
    def start_queues(self) -> tuple[int, ...]:
        return tuple(r + 4 for r in self.channel_ctrl)

    @property
    def mm2s_ctrl(self) -> int:
        """The first MM2S channel's control register."""
        return self.dma[0] + 8 * self.s2mm_channels

    def own_lock_register(self, lock: int) -> int:
        """The value register of this tile's own lock ``lock`` (its id in a BD's lock fields)."""
        return self.locks[0] + LOCK_STRIDE * (lock - self.own_locks.start)

    def bd_register(self, bd: int, word: int) -> int:
        return self.bds[0] + BD_STRIDE * bd + 4 * word

    def bd_locks(self, w: int) -> BdLocks:
        """The lock fields of the BD word ``w`` (word ``lock_word.word`` of the BD)."""
        f = self.lock_word
        signed = lambda v: v - 128 if v & 0x40 else v  # (7 bits)
        return BdLocks(bool(w >> f.valid & 1), bool(w >> f.acq_enable & 1), w & ((1 << f.acq_id_width) - 1),
                       signed(w >> f.acq_value & 0x7F), w >> f.rel_id & ((1 << f.acq_id_width) - 1),
                       w >> f.rel_value & 0x7F)


@dataclass(frozen=True, kw_only=True)
class ArrayTileMap(TileMap):
    """A tile of the rows above the shim: with data memory."""

    data_bytes: int  # the data memory, from 0
    south0_slave: int  # its switch's slave South 0's configuration
    south0_slots: int  # its slots


@dataclass(frozen=True, kw_only=True)
class CoreTileMap(ArrayTileMap):
    program: tuple[int, int]  # the program memory
    control: tuple[int, int]  # the core's control register (enable: bit 0)


@dataclass(frozen=True, kw_only=True)
class MemTileMap(ArrayTileMap):
    iteration_word: int  # a BD's word with its iteration, whose count the DMA advances
    iteration_mask: int  # the word's bits but that count


CORE_TILE = CoreTileMap(
    name="core", locks=(0x1F000, 0x1F100), own_locks=range(16), bds=(0x1D000, 0x1D200),
    start_bd_mask=0xF, dma=(0x1DE00, 0x1DE20), s2mm_channels=2, program=(0x20000, 0x24000),
    control=(0x32000, 0x32004), data_bytes=0x10000,
    masters=(0x3F000, 0x3F05C), slaves=(0x3F100, 0x3F164), slot0=0x3F200, south0_slave=0x3F114, south0_slots=0x3F250,
    tile_ctrl_master=0x3F00C, north0_master=0x3F034, lock_word=_LockWord(5, 25, 12, 4, 5, 13, 18),
    dma_status=(0x1DF00, 0x1DF10))
MEM_TILE = MemTileMap(
    name="memtile", locks=(0xC0000, 0xC0400), own_locks=range(64, 128), bds=(0xA0000, 0xA0600), iteration_word=6,
    start_bd_mask=0x3F, dma=(0xA0600, 0xA0660), s2mm_channels=6, data_bytes=0x80000,
    masters=(0xB0000, 0xB0044), slaves=(0xB0100, 0xB0148), slot0=0xB0200, south0_slave=0xB011C, south0_slots=0xB0270,
    tile_ctrl_master=0xB0018, north0_master=0xB002C, lock_word=_LockWord(7, 31, 15, 8, 8, 16, 24),
    iteration_mask=(1 << 23) - 1,  # (word 6: Iteration_Current 28:23, the DMA's; Wrap 22:17, Stepsize 16:0)
    dma_status=(0xA0660, 0xA0680))
SHIM_TILE = TileMap(
    name="shim", locks=(0x14000, 0x14100), own_locks=range(16), bds=(0x1D000, 0x1D200), start_bd_mask=0xF,
    dma=(0x1D200, 0x1D220), s2mm_channels=2, masters=(0x3F000, 0x3F058), slaves=(0x3F100, 0x3F15C), slot0=0x3F200,
    tile_ctrl_master=0x3F000, north0_master=0x3F030, lock_word=_LockWord(7, 25, 12, 4, 5, 13, 18),
    dma_status=(0x1D220, 0x1D228))

# A core's state (``artlite.coredump``): its status register's bits (``CORE_STATUS_BITS``: bit -> name), the registers
# of its program counter, stack pointer and link register (the debug registers of aie-codegen's map: aie-rt's older
# map has them 0x100 lower, where nothing answers)
CORE_STATUS = 0x32004
CORE_PC, CORE_SP, CORE_LR = 0x30F00, 0x30F20, 0x30F30
# its zero-overhead loops' end address and the register's reset value (no instruction's: each code page writes it,
# ``operators.paging``)
CORE_LE, CORE_LE_RESET = 0x30F50, 0xFFFFF
CORE_STATUS_BITS = {0: "enable", 1: "reset", 2: "memory stall S", 3: "memory stall W", 4: "memory stall N",
                    5: "memory stall E", 6: "lock stall S", 7: "lock stall W", 8: "lock stall N", 9: "lock stall E",
                    10: "stream stall SS0", 12: "stream stall MS0", 14: "cascade stall SCD", 15: "cascade stall MCD",
                    16: "debug halt", 17: "ECC error stall", 18: "ECC scrubbing stall", 19: "error halt", 20: "done",
                    21: "processor bus stall"}


class DmaStatus(NamedTuple):
    """A DMA channel's status register (``TileMap.status_registers``; the bits every tile kind shares): ``state``
    (0 idle, 1 starting, 2 running), the stalls, the error bits (8-17: which exist differs by tile and direction), the
    queue's tasks and the BD it runs."""

    state: int
    lock_acquire: bool  # waits to acquire the current BD's lock
    lock_release: bool
    stream: bool  # S2MM: no data comes (starvation); MM2S: the stream does not take it (backpressure)
    tct: bool  # waits to send its task-complete token (S2MM: or its count FIFO is full)
    errors: int  # bits 8-17 (``DMA_ERRORS``)
    overflow: bool  # its task queue overflowed
    running: bool
    queue: int
    bd: int

    @classmethod
    def of(cls, w: int) -> DmaStatus:
        return cls(w & 3, bool(w >> 2 & 1), bool(w >> 3 & 1), bool(w >> 4 & 1), bool(w >> 5 & 1), w >> 8 & 0x3FF,
                   bool(w >> 18 & 1), bool(w >> 19 & 1), w >> 20 & 7, w >> 24 & 0x3F)

    @property
    def idle(self) -> bool:
        return not (self.state or self.running or self.queue or self.errors or self.overflow)


# a DMA channel status's error bits (each tile kind and direction has some of them: the shim alone the AXI ones)
DMA_ERRORS = {8: "lock unavailable", 9: "memory unavailable", 10: "BD unavailable", 11: "BD invalid",
              12: "finish-on-TLAST length exceeded", 13: "finish-on-TLAST BDs per task", 16: "AXI decode error",
              17: "AXI slave error"}


def hang_registers() -> tuple[list[int], list[int], list[int]]:
    """What a wait reads of every tile when a dispatch runs long (``ARTLITE_HANG_DUMP``; per tile kind: shim, memory
    tile, core tile): the DMA channels' status, the locks, each BD's lock word, and a core's status, PC, SP and LR.
    Register reads leave the running array alone; about 2400 of them, ~0.15 s."""
    def dma(t: TileMap) -> list[int]:
        return [*t.status_registers, *range(t.locks[0], t.locks[1], LOCK_STRIDE),
                *(t.bd_register(bd, t.lock_word.word) for bd in range(t.n_bds))]
    return dma(SHIM_TILE), dma(MEM_TILE), [CORE_STATUS, CORE_PC, CORE_SP, CORE_LR, *dma(CORE_TILE)]


SHIM_MUX, SHIM_MUX_SOUTH3_DMA = 0x1F000, 0x400  # (the shim's mux: South 3 from its DMA; the loader's route)
SHIM_SLAVE_SOUTH3 = 0x3F114  # (the slave port South 3's configuration; its port number is 5)


def tile_map(row: int) -> TileMap:
    """The register map of the tiles of row ``row`` (0: shim, 1: memory tile, above: core tiles)."""
    return array_tile_map(row) if row else SHIM_TILE


def array_tile_map(row: int) -> ArrayTileMap:
    """``tile_map`` of a row above the shim."""
    return MEM_TILE if row == 1 else CORE_TILE


@dataclass(frozen=True)
class CounterModule:
    name: str  # "core" | "mem" | "mt" | "sh"
    events: str  # the module's event list in ``npu_events.EVENTS``
    ctrl: tuple[int, ...]  # control registers (start and stop events), each for two counters
    base: int  # counter 0's value register
    max_counters: int
    tiles: str  # the class of tiles that carry the module: "core" (core tiles), "mt" (row 1), "sh" (row 0)
    event_generate: int  # the register that raises the event written to it
    user_events: tuple[int, ...]  # USER_EVENT_0, 1, ...

    def address(self, index: int) -> int:
        """The value register of counter ``index``."""
        if not 0 <= index < self.max_counters:
            raise ValueError(f"the {self.name} module has {self.max_counters} counters, not a counter {index}")
        return self.base + 4 * index

    def ctrl_writes(self, pairs: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        """(register, word) of the control registers that program the counters ``pairs[i] = (start, stop)`` events."""
        if len(pairs) > self.max_counters:
            raise ValueError(f"the {self.name} module has {self.max_counters} counters, not {len(pairs)}")
        return [
            (self.ctrl[group], ctrl_word(*pairs[2 * group : 2 * group + 2]))
            for group in range((len(pairs) + 1) // 2)
        ]


# a core module's PC event registers, PC_Event0..3: an instruction address (bits 13:0) and PC_VALID; the events EVENT_PC
PC_EVENTS = (0x32020, 0x32024, 0x32028, 0x3202C)
PC_VALID = 1 << 31

CORE = CounterModule("core", "CoreEvent", (0x31500, 0x31504), 0x31520, 4, "core", 0x34008, (124, 125, 126, 127))
MEM = CounterModule("mem", "MemEvent", (0x11000,), 0x11020, 2, "core", 0x14008, (124, 125, 126, 127))
MEMTILE = CounterModule("mt", "MemTileEvent", (0x91000, 0x91004), 0x91020, 4, "mt", 0x94008, (159, 160))
SHIM = CounterModule("sh", "ShimTileEvent", (0x31000,), 0x31020, 2, "sh", 0x34008, (126, 127))
MODULES = {module.name: module for module in (CORE, MEM, MEMTILE, SHIM)}


def ctrl_word(first: tuple[int, int], second: tuple[int, int] = (0, 0)) -> int:
    """A control register's word: the (start, stop) events of its two counters."""
    return first[0] | first[1] << 8 | second[0] << 16 | second[1] << 24


def window_counter_writes(*, stall: int = EVENT_LOCK_STALL, memory_events: Sequence[int] = ()) -> list[tuple[int, int]]:
    """(register, word) writes that program a core's counters around its event0 / event1 windows: counter 0 the
    windows' cycles, 1 the ``stall`` event's cycles (all of them, inside the windows and out), 2 all cycles, 3 the
    windows. ``memory_events`` (one or two): the memory module's counters 0 and 1 count them (pulses) or their cycles
    (levels)."""
    writes = [
        (CORE.ctrl[0], ctrl_word((EVENT_INSTR_0, EVENT_INSTR_1), (stall, stall))),
        (CORE.ctrl[1], ctrl_word((EVENT_TRUE, EVENT_TRUE), (EVENT_INSTR_0, EVENT_INSTR_0))),
    ]
    if memory_events:
        first, last = memory_events[0], memory_events[-1]
        writes.append((MEM.ctrl[0], ctrl_word((first, first), (last, last))))
    return writes

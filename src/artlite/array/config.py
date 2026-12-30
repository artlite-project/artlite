"""The configuration of a device: the operations (``artlite.array.ops``) that reset its cores, load their programs and
write the tiles' locks, buffers, stream switches, buffer descriptors and channels, and start the cores.

Register addresses and fields are AIE2P's (NPU2). The order:

1. every core with a program, in the device's core order: the core disabled, its four DMA channels held in reset; then
   the programs' load segments, in tile order; then the channels released;
2. every core tile with a core, in tile order: the core reset and released, its 16 locks zeroed; then every lock's
   initial value, the buffers' initial values, the switchboxes, the shim muxes;
3. the buffer descriptors of the cores' tiles, then of the memory tiles;
4. the channels in the same order: the start queue, then the enable;
5. the core enables, in tile order.

``configure`` is the list as a PDI's CDO has it. ``expanded`` is the same list as a transaction has it, inlined in a
library's main program after the ``LoadPdi``: a masked write with no mask is a plain write, and block writes to
consecutive addresses are one.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np

from . import model as M
from .ops import Block, Mask, Op, Write, address
from .route import keeps_header

__all__ = ["bd_words", "channel_control", "configure", "expanded", "merged"]

_MEMTILE_ROW = 1  # row 0: the shim tile; rows 2 and up: core tiles

# Core tile.
_PROGRAM_BASE, _PROGRAM_BYTES = 0x20000, 0x4000
_OWN_DATA, _OWN_DATA_END = 0x70000, 0x80000  # a core's own data memory, as its program addresses it
_CORE_CONTROL = 0x32000  # bit 0: enable, bit 1: reset
_CORE_LOCKS, _MEMTILE_LOCKS, _LOCK_STRIDE = 0x1F000, 0xC0000, 0x10
_CORE_NUM_LOCKS = 16
_CORE_BDS, _MEMTILE_BDS, _BD_STRIDE = 0x1D000, 0xA0000, 0x20
# A channel's control register (its start queue follows it) by row (2: a core's) and direction; 8 bytes per channel.
_CHANNELS = {(0, M.S2MM): 0x1D200, (0, M.MM2S): 0x1D210, (1, M.S2MM): 0xA0600, (1, M.MM2S): 0xA0630,
             (2, M.S2MM): 0x1DE00, (2, M.MM2S): 0x1DE10}
# A memory tile's BDs reach its west and east neighbours: the base of their memory and of their lock ids, by column.
_NEIGHBOUR_MEMORY = {-1: 0x00000, 0: 0x80000, 1: 0x100000}
_NEIGHBOUR_LOCKS = {-1: 0, 0: 64, 1: 128}


def channel_control(tile: M.Tile, direction: str, channel: int) -> int:
    """The address of a DMA channel's control register; its start queue is the next word."""
    return address(*tile, _CHANNELS[min(tile[1], 2), direction] + 8 * channel)


class _Switch(NamedTuple):
    """A kind of stream switch. A port is (first physical index, count); a physical index numbers the switch's ports in
    register order, separately for masters and slaves. A port's registers are base + 4 * index, a slave's packet slots
    slot_base + 16 * index + 4 * slot."""

    master_base: int
    slave_base: int
    slot_base: int
    masters: dict[str, tuple[int, int]]
    slaves: dict[str, tuple[int, int]]


_SHIM_SWITCH = _Switch(
    0x3F000, 0x3F100, 0x3F200,
    {"TileControl": (0, 1), "FIFO": (1, 1), "South": (2, 6), "West": (8, 4), "North": (12, 6), "East": (18, 4)},
    {"TileControl": (0, 1), "FIFO": (1, 1), "South": (2, 8), "West": (10, 4), "North": (14, 4), "East": (18, 4),
     "Trace": (22, 1)})
_MEMTILE_SWITCH = _Switch(
    0xB0000, 0xB0100, 0xB0200,
    {"DMA": (0, 6), "TileControl": (6, 1), "South": (7, 4), "North": (11, 6)},
    {"DMA": (0, 6), "TileControl": (6, 1), "South": (7, 6), "North": (13, 4), "Trace": (17, 1)})
_CORE_SWITCH = _Switch(
    0x3F000, 0x3F100, 0x3F200,
    {"Core": (0, 1), "DMA": (1, 2), "TileControl": (3, 1), "FIFO": (4, 1), "South": (5, 4), "West": (9, 4),
     "North": (13, 6), "East": (19, 4)},
    {"Core": (0, 1), "DMA": (1, 2), "TileControl": (3, 1), "FIFO": (4, 1), "South": (5, 6), "West": (11, 4),
     "North": (15, 4), "East": (19, 4), "Trace": (23, 2)})
_ENABLE, _PACKET = 1 << 31, 1 << 30
# The shim mux (streams from the DMA into the switch) and demux: a south port's two-bit field, 1: the DMA.
_MUX, _DEMUX = 0x1F000, 0x1F004
_MUX_FIELDS = {2: 8, 3: 10, 6: 12, 7: 14}
_DEMUX_FIELDS = {2: 4, 3: 6}


def configure(device: M.Device, elfs: dict[M.Tile, bytes]) -> list[Op]:
    """The operations that configure the array for ``device``, as a PDI has them. ``elfs``: each core's ELF file."""
    cores = {core.tile for core in device.cores}
    if not cores.issuperset(elfs):
        raise ValueError(f"ELFs for tiles without a core: {sorted(set(elfs) - cores)}")
    core_tiles = [t for t in device.tiles if t in cores]
    loaded = [core.tile for core in device.cores if core.tile in elfs]
    out: list[Op] = []

    _channel_resets(out, loaded, asserted=True)
    for tile in core_tiles:
        if tile in elfs:
            _load_elf(out, tile, elfs[tile])
    _channel_resets(out, loaded, asserted=False)

    _locks(out, device, core_tiles)
    _buffers(out, device)
    _switches(out, device)

    programs = _dma_programs(device)
    _bds(out, device, programs)
    _activations(out, programs)

    for tile in core_tiles:
        out.append(Mask(address(*tile, _CORE_CONTROL), 1, 1))
    return out


def expanded(device: M.Device, elfs: dict[M.Tile, bytes]) -> list[Op]:
    """The operations that follow the ``LoadPdi`` in a library's main program: ``configure``'s in transaction form.
    The load itself (of an empty device) is the array's reset; the entry's sequence follows the last of these."""
    return merged(configure(device, elfs))


def merged(ops: list[Op]) -> list[Op]:
    """A CDO's operations (``configure``'s) in transaction form (the module docstring's ``expanded``)."""
    out: list[Op] = []
    words: list[np.ndarray] = []  # of the block write that may still grow
    start = end = 0

    def flush() -> None:
        if words:
            out.append(Block(start, words[0] if len(words) == 1 else np.concatenate(words)))
            words.clear()

    for op in ops:
        if isinstance(op, Block):
            if not words or op.address != end:
                flush()
                start = end = op.address
            words.append(op.words)
            end += 4 * len(op.words)
            continue
        flush()
        out.append(Write(op.address, op.value) if isinstance(op, Mask) and op.mask == 0 else op)
    flush()
    return out


# --- cores and memories -----------------------------------------------------------------------------------------------


def _channel_resets(out: list[Op], tiles: list[M.Tile], *, asserted: bool) -> None:
    """Hold the DMA channels of the cores ``tiles`` in reset (disabling the cores first), or release them."""
    for tile in tiles:
        if asserted:
            out.append(Mask(address(*tile, _CORE_CONTROL), 0, 1))
        for direction in (M.MM2S, M.S2MM):
            for channel in range(2):
                out.append(Mask(channel_control(tile, direction, channel), 2 * asserted, 2))


def _data_write(out: list[Op], at: int, data: bytes) -> None:
    """``data`` to the data memory at ``at``: its whole words as a block write, a tail of 1 to 3 bytes masked."""
    if at % 4:
        raise NotImplementedError(f"data write at an unaligned address {at:#x}")
    whole = len(data) // 4
    if whole:
        out.append(Block(at, np.frombuffer(data, "<u4", whole)))
    tail = data[4 * whole:]
    if tail:
        out.append(Mask(at + 4 * whole, int.from_bytes(tail, "little"), (1 << 8 * len(tail)) - 1))


def _load_elf(out: list[Op], tile: M.Tile, elf: bytes) -> None:
    """The load segments of a core's ELF file, in the file's order."""
    if elf[:6] != b"\x7fELF\x01\x01":
        raise NotImplementedError("a core's program must be a 32-bit little-endian ELF file")
    (table,), (entry_bytes, entries) = struct.unpack_from("<I", elf, 28), struct.unpack_from("<HH", elf, 42)
    for i in range(entries):
        kind, offset, _, paddr, filesz, memsz = struct.unpack_from("<6I", elf, table + i * entry_bytes)
        if kind != 1 or memsz == 0:  # PT_LOAD
            continue
        if paddr + memsz <= _PROGRAM_BYTES:
            if paddr % 4 or memsz % 4 or filesz != memsz:
                raise NotImplementedError(f"program segment at {paddr:#x}: {filesz} of {memsz} bytes")
            out.append(Block(address(*tile, _PROGRAM_BASE + paddr), np.frombuffer(elf, "<u4", memsz // 4, offset)))
        elif _OWN_DATA <= paddr and paddr + memsz <= _OWN_DATA_END:
            data = elf[offset:offset + filesz] + bytes(memsz - filesz)
            _data_write(out, address(*tile, paddr - _OWN_DATA), data)
        else:
            raise NotImplementedError(f"load segment at {paddr:#x}: neither the program nor the core's own memory")


def _locks(out: list[Op], device: M.Device, core_tiles: list[M.Tile]) -> None:
    """Every core tile's core reset and locks zeroed, then every lock's initial value."""
    for tile in core_tiles:
        out.append(Mask(address(*tile, _CORE_CONTROL), 2, 2))
        out.append(Mask(address(*tile, _CORE_CONTROL), 0, 2))
        for i in range(_CORE_NUM_LOCKS):
            out.append(Write(address(*tile, _CORE_LOCKS + _LOCK_STRIDE * i), 0))
    for lock in device.locks:
        row = lock.tile[1]
        if row < _MEMTILE_ROW or lock.id is None:
            raise NotImplementedError(f"lock {lock.name}: a shim lock or a lock without an id")
        base = _MEMTILE_LOCKS if row == _MEMTILE_ROW else _CORE_LOCKS
        out.append(Write(address(*lock.tile, base + _LOCK_STRIDE * lock.id), lock.init))


def _buffers(out: list[Op], device: M.Device) -> None:
    """The initial values of the buffers that have one."""
    for buf in device.buffers:
        if buf.init is None:
            continue
        if buf.address is None:
            raise ValueError(f"buffer {buf.name} has no address")
        if buf.init == 0:
            data = bytes(buf.type.nbytes)
        else:
            dtype = buf.type.dtype.removeprefix("s")
            if dtype not in ("i8", "ui8", "i16", "ui16", "i32", "ui32", "i64"):
                raise NotImplementedError(f"buffer {buf.name}: initial values of {buf.type.dtype}")
            values = np.broadcast_to(np.asarray(buf.init).reshape(-1), buf.type.elements)
            data = values.astype(f"<{'u' if dtype[0] == 'u' else 'i'}{buf.type.item_bytes}").tobytes()
        _data_write(out, address(*buf.tile, buf.address), data)


# --- stream switches --------------------------------------------------------------------------------------------------


def _switches(out: list[Op], device: M.Device) -> None:
    """The switchboxes in the device's order, then the shim muxes."""
    for box in device.switchboxes:
        if not box.mux:
            _switchbox(out, box)
    for box in device.switchboxes:
        if not box.mux:
            continue
        for source, source_index, dest, dest_index in box.connects:
            if {source, dest} != {"DMA", "North"}:
                raise NotImplementedError(f"shim mux connection {source} -> {dest}")
            register, fields, index = ((_DEMUX, _DEMUX_FIELDS, source_index) if source == "North"
                                       else (_MUX, _MUX_FIELDS, dest_index))
            lsb = fields[index]
            out.append(Mask(address(*box.tile, register), 1 << lsb, 3 << lsb))


def _switch(row: int) -> _Switch:
    return _SHIM_SWITCH if row == 0 else _MEMTILE_SWITCH if row == _MEMTILE_ROW else _CORE_SWITCH


class SwitchUse:
    """What ``device``'s switches are configured with: a sequence that routes a stream of its own at run time
    (``moe.ctl``) leaves it alone."""

    def __init__(self, device: M.Device) -> None:
        out: list[Op] = []
        _switches(out, device)
        self.registers = frozenset(op.address for op in out if isinstance(op, Write))
        self.arbiters = {b.tile: {a for *_, amsels, _ in b.masters for a, _ in amsels} for b in device.switchboxes
                         if not b.mux}

    def check(self, at: int, value: int) -> None:
        """Raise ValueError where a write of ``value`` at ``at`` changes the configuration, or sends packets to an
        arbiter in use: they would wait for its packets under way."""
        if at in self.registers:
            raise ValueError(f"a write of {at:#x}, a switch register that the design's own streams use")
        for tile, arbiters in self.arbiters.items():
            col, row = tile
            switch = _switch(row)
            slots = sum(n for _, n in switch.slaves.values()) * 4
            slot = (at - address(col, row, switch.slot_base)) / 4
            if 0 <= slot < slots and value >> 8 & 1 and value & 7 in arbiters:
                raise ValueError(f"a write of {at:#x} routes packets to arbiter {value & 7} of the switch {tile}, which the "
                                 "design's own streams use")


def _switchbox(out: list[Op], box: M.Switchbox) -> None:
    col, row = box.tile
    switch = _switch(row)
    master_base = address(col, row, switch.master_base)
    slave_base = address(col, row, switch.slave_base)
    slot_base = address(col, row, switch.slot_base)

    def physical(side: dict[str, tuple[int, int]], port: str, index: int) -> int:
        first, count = side.get(port, (0, 0))
        if not 0 <= index < count:
            raise NotImplementedError(f"switchbox {box.tile}: no port {port} {index} of that side")
        return first + index

    for source, source_index, dest, dest_index in box.connects:
        slave = physical(switch.slaves, source, source_index)
        out.append(Write(master_base + 4 * physical(switch.masters, dest, dest_index), _ENABLE | slave))
        out.append(Write(slave_base + 4 * slave, _ENABLE))
    for port, index, amsels, keep_flag in box.masters:
        arbiters = {arbiter for arbiter, _ in amsels}
        if len(arbiters) != 1:
            raise ValueError(f"switchbox {box.tile}: master {port} {index} with arbiters {sorted(arbiters)}")
        msels = 0
        for _, msel in amsels:
            msels |= 1 << msel
        drop = not keeps_header(box.tile, port, keep_flag)
        config = drop << 7 | msels << 3 | arbiters.pop()
        out.append(Write(master_base + 4 * physical(switch.masters, port, index), _ENABLE | _PACKET | config))
    for port, index, rules in box.rules:
        slave = physical(switch.slaves, port, index)
        out.append(Write(slave_base + 4 * slave, _ENABLE | _PACKET))
        for slot, (mask, value, arbiter, msel) in enumerate(rules):
            word = value << 24 | mask << 16 | 1 << 8 | msel << 4 | arbiter
            out.append(Write(slot_base + 16 * slave + 4 * slot, word))


# --- DMA --------------------------------------------------------------------------------------------------------------


def _dma_programs(device: M.Device) -> list[tuple[M.Tile, list[M.Chain]]]:
    """Each tile's chains, in their order: the core tiles first, then the memory tiles, each kind in the order of their
    first chains."""
    tiles: dict[M.Tile, list[M.Chain]] = {}
    for chain in device.chains:
        if chain.tile[1] == 0 or not isinstance(chain.channel, int):
            raise NotImplementedError(f"a chain of the shim tile {chain.tile} or of a channel without a number")
        tiles.setdefault(chain.tile, []).append(chain)
    return sorted(tiles.items(), key=lambda item: item[0][1] == _MEMTILE_ROW)  # (stable)


def _bds(out: list[Op], device: M.Device, programs: list[tuple[M.Tile, list[M.Chain]]]) -> None:
    buffers = {buf.name: buf for buf in device.buffers}
    locks = {lock.name: lock for lock in device.locks}
    for tile, chains in programs:
        base = _MEMTILE_BDS if tile[1] == _MEMTILE_ROW else _CORE_BDS
        for chain, bd in ((c, bd) for c in chains for bd in c.bds):
            next_id = None if bd.next is None else chain.bds[bd.next].id
            if bd.id is None or (bd.next is not None and next_id is None):
                raise ValueError(f"tile {tile}: a BD without an id")
            words = bd_words(tile, bd, next_id=next_id, buffers=buffers, locks=locks)
            out.append(Block(address(*tile, base + _BD_STRIDE * bd.id), np.array(words, np.uint32)))


def bd_words(tile: M.Tile, bd: M.Bd, *, next_id: int | None, buffers: dict[str, M.Buffer],
              locks: dict[str, M.Lock]) -> list[int]:
    """A BD's registers: 8 words in a memory tile, 6 in a core tile. Raises where a value has no room in its field."""
    memtile = tile[1] == _MEMTILE_ROW
    buf = buffers[bd.buffer]
    width = buf.type.item_bytes
    if buf.address is None:
        raise ValueError(f"buffer {buf.name} has no address")

    def neighbour(owner: M.Tile) -> int:
        column = owner[0] - tile[0]
        if owner[1] != tile[1] or column not in ((-1, 0, 1) if memtile else (0,)):
            raise NotImplementedError(f"tile {tile}: a BD reaching tile {owner}")
        return column

    offset = neighbour(buf.tile)
    base = (_NEIGHBOUR_MEMORY[offset] if memtile else 0) + buf.address + bd.offset * width
    length = bd.length * width
    if base % 4 or length % 4:
        raise ValueError(f"tile {tile}: BD of {bd.buffer} at {base:#x}, {length} bytes: not whole words")

    def lock_id(name: str) -> int:
        lock = locks[name]
        if lock.id is None:
            raise ValueError(f"lock {name} has no id")
        column = neighbour(lock.tile)
        return lock.id + (_NEIGHBOUR_LOCKS[column] if memtile else 0)

    # A BD with only one of the two locks names it in the other's fields too, with value 0 (nothing to do); one
    # without locks has zeros.
    lock = bd.acquire[0] if bd.acquire else bd.release[0] if bd.release else None
    acquire_lock, acquire_value, at_least = bd.acquire or (lock, 0, False)
    release_lock, release_value = bd.release or (lock, 0)
    acq_id, rel_id = (0 if name is None else lock_id(name) for name in (acquire_lock, release_lock))
    acq_value = (-acquire_value if at_least else acquire_value) & 0x7F  # (negated for "greater or equal")
    rel_value = release_value & 0x7F
    acq_enable = int(bd.acquire is not None)
    use_next = int(next_id is not None)

    def in_words(n: int, what: str) -> int:
        if n * width % 4:
            raise ValueError(f"tile {tile}: a BD of {bd.buffer} with a {what} of {n * width} bytes: not whole words")
        return n * width // 4

    # The walk, innermost dimension first. A step is written less one, a wrap as it is; the innermost size is in words
    # and the outer strides are; the outermost hardware dimension has no wrap.
    dims = 4 if memtile else 3
    steps, wraps = [0] * dims, [0] * dims
    if bd.walk is not None:
        if len(bd.walk) > dims:
            raise NotImplementedError(f"tile {tile}: a BD walk of {len(bd.walk)} dimensions")
        for j, (size, stride) in enumerate(reversed(bd.walk)):
            if size > 1 and (stride < 1 or (j == 0 and width != 4 and stride != 1)):
                raise NotImplementedError(f"tile {tile}: a BD of {bd.buffer} with a step of {stride} elements ({width} bytes "
                                          f"each) in dimension {j} of its walk")
            if j == 0:
                size = in_words(size, "run")
            elif size > 1:
                stride = in_words(stride, "step")
            steps[j], wraps[j] = max(stride, 1) - 1, size
    pads = [(0, 0)] * 3
    if bd.pad is not None:
        if not memtile:
            raise NotImplementedError(f"tile {tile}: padding in a core tile's BD")
        for j, (before, after) in enumerate(reversed(bd.pad)):
            if j < len(pads):
                pads[j] = (before, after) if j else (in_words(before, "pad"), in_words(after, "pad"))
            elif before or after:
                raise NotImplementedError(f"tile {tile}: a BD of {bd.buffer} that pads dimension {j}")
    iteration = 0, 0, 0  # current, wrap less one, step less one
    if bd.iteration is not None and bd.iteration[0] > 1 and bd.iteration[1] > 0:
        size, stride, current = bd.iteration
        iteration = current, size - 1, in_words(stride, "step") - 1
    packet_type, packet_id = bd.packet or (0, 0)
    packet = int(bd.packet is not None)

    step_bits, wrap_bits = (17, 10) if memtile else (13, 8)
    for what, bits, values in (("steps", step_bits, [*steps, iteration[2]]), ("sizes", wrap_bits, wraps[:dims - 1]),
                               ("iterations", 6, iteration[:2]), ("length", 17 if memtile else 14, [length >> 2]),
                               ("padding", 6, pads[0]), ("padding", 5, pads[1]), ("padding", 4, pads[2]),
                               ("lock values", 6, [abs(acquire_value), abs(release_value)])):
        if not all(0 <= v < 1 << bits for v in values):
            raise NotImplementedError(f"tile {tile}: a BD of {bd.buffer} with {what} {list(values)}, over {bits} bits")

    if not memtile:
        return [
            (base >> 2) << 14 | length >> 2,
            packet << 30 | packet_id << 19 | packet_type << 16,
            steps[1] << 13 | steps[0],
            wraps[1] << 21 | wraps[0] << 13 | steps[2],
            iteration[0] << 19 | iteration[1] << 13 | iteration[2],
            (next_id or 0) << 27 | use_next << 26 | 1 << 25 | rel_value << 18 | rel_id << 13 | acq_enable << 12
            | acq_value << 5 | acq_id,
        ]
    return [
        packet << 31 | packet_type << 28 | packet_id << 23 | length >> 2,
        pads[0][0] << 26 | (next_id or 0) << 20 | use_next << 19 | base >> 2,
        wraps[0] << 17 | steps[0],
        pads[1][0] << 27 | wraps[1] << 17 | steps[1],
        pads[2][0] << 27 | wraps[2] << 17 | steps[2],
        pads[2][1] << 28 | pads[1][1] << 23 | pads[0][1] << 17 | steps[3],
        iteration[0] << 23 | iteration[1] << 17 | iteration[2],
        1 << 31 | rel_value << 24 | rel_id << 16 | acq_enable << 15 | acq_value << 8 | acq_id,
    ]


def _activations(out: list[Op], programs: list[tuple[M.Tile, list[M.Chain]]]) -> None:
    """Each chain's first BD into its channel's start queue, and the channel enabled."""
    for tile, chains in programs:
        for chain in chains:
            control = channel_control(tile, chain.dir, int(chain.channel))
            first = chain.bds[0].id
            if first is None:
                raise ValueError(f"tile {tile}: a chain whose BDs have no ids")
            out.append(Write(control + 4, first | chain.repeat << 16))
            out.append(Mask(control, 1, 0))

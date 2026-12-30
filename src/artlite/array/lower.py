"""The split stage to the symbols stage: ``lower(module)``.

Scratchpad parameters become words of core buffers that the sequence fills before the cores' lock; FIFO pools become
buffers, semaphore locks, DMA channels and chains of BDs; routes become flows between numbered channels; core ends become
``Port``s, the ends of the runtime sequence's tasks ``TaskEnd``s.

- **Locks**: a pool's segment has two, its free objects and its filled ones. Ids: those a design gives, then the lowest
  free ones in the locks' order.
- **Channels**: those a design pins, then the other ends, the ones with the most BDs first, each on the free channel
  whose half of the BD ids has the most room (``_bd_group``: a memory tile's even and odd channels have 24 ids each).
  Packet-switched routes may share a channel both pin.
- **Parameters**: a core reads one from a buffer of its own; a lock holds the core at its start until the sequence has
  written the buffers (``M.SyncParams``, else the sequence's start).
- **Tokens**: every shim tile's task-complete tokens go to its own South 0 port, a memory tile's to the shim tile of its
  column, if the sequence awaits a task there.

``Core.body`` keeps its tree: ``ReadParam`` is a load of the core's parameter buffer, ``Acquire`` / ``Release`` name a
``Port``. A form no design has raises ``NotImplementedError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

from . import model as M

MAX_PARAMS = 32  # (the slots of the firmware's table that a scratchpad fills)
PARAM_TYPE = M.MemType((2,), "i32")  # (a core's parameter buffer; the word 0 is its value times 4)
SHIM_CONTROLLER, MEM_CONTROLLER = 15, 26  # (the packet ids of a shim and a memory tile's task-complete tokens)
SHIM_BD_MAX_WORDS = 0xFFFFFFFF
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
MEM = 1  # (a memory tile's row)
MEM_CHANNELS, CHANNELS = 6, 2  # DMA channels per direction: a memory tile's, any other's
MEM_BDS, BDS = 24, 16  # BD ids: of a memory tile's even (odd) channels, of any other tile's DMA
MEM_LOCKS, LOCKS = 64, 16  # a memory tile's locks, any other's
MAX_LOCK = 63  # the most a lock holds

type End = M.DmaEnd | M.RouteEnd


def _channels(tile: M.Tile) -> int:
    return MEM_CHANNELS if tile[1] == MEM else CHANNELS


def bd_ids(tile: M.Tile, channel: int) -> range:
    """The BD ids a channel of ``tile``'s DMA can run."""
    if tile[1] == MEM:
        return range(channel % 2 * MEM_BDS, channel % 2 * MEM_BDS + MEM_BDS)
    return range(BDS)


def _tasks(device: M.Device) -> Iterator[M.Configure]:
    for sequence in device.sequences:
        yield from (op for op in sequence.body if isinstance(op, M.Configure))


# --- scratchpad parameters --------------------------------------------------------------------------------------------


def _contiguous(dims: list[tuple[int, int]]) -> bool:
    """Whether (size, stride) pairs, outermost first, read one run of memory."""
    product = 1
    for size, stride in reversed(dims):
        if stride != product:
            return False
        product *= size
    return True


def _extent(bd: M.SeqBd) -> tuple[int, int]:
    """(the last element a shim BD touches, the elements the last one moves per length unit) at offset and length as
    written."""
    if bd.sizes is None or bd.strides is None:
        return bd.offset + bd.length - 1, bd.length_unit or 0
    sizes, strides = bd.sizes[::-1], bd.strides[::-1]  # (innermost first)
    unit = bd.length_unit
    if unit is None:
        return bd.offset + sum((s - 1) * t for s, t in zip(sizes, strides)), 0
    sizes += [1] * (3 - len(sizes))
    strides += [0] * (3 - len(strides))
    last = bd.offset + sum((s - 1) * t for s, t in zip(sizes[3:], strides[3:]))
    if (strides[0] == 1 and (sizes[1] <= 1 or strides[1] == sizes[0])
            and (sizes[2] <= 1 or strides[2] == sizes[0] * sizes[1])):
        return last + bd.length - 1, unit
    if sizes[2] <= 1 < sizes[1]:  # (the outer dimension the length runs over)
        sizes[2], strides[2], sizes[1], strides[1] = sizes[1], strides[1], 1, 0
    row = sizes[0] * sizes[1]
    if unit % row:
        raise ValueError(f"a shim BD whose length grows by {unit} elements, no whole steps of the {row} that its walk moves")
    last += (sizes[0] - 1) * strides[0] + (sizes[1] - 1) * strides[1] + (-(-bd.length // row) - 1) * strides[2]
    return last, unit // row * strides[2]


def _params(module: M.Module) -> list[M.Param]:
    """The module's parameters with kind, index, bounds and offset multiple."""
    core = {s.param for d in module.devices for c in d.cores for s in M.statements(c.body) if isinstance(s, M.ReadParam)}
    addr: set[str] = set()
    length: set[str] = set()
    repeats: dict[str, int] = {}  # -> the least repeat count of its tasks: the most it may say
    uses: dict[str, list[tuple[str, M.SeqBd]]] = {}
    for sequence in (s for d in module.devices for s in d.sequences):  # (task ids are a sequence's own)
        tasks = {op.id: op for op in sequence.body if isinstance(op, M.Configure)}
        for op in (op for op in sequence.body if isinstance(op, M.Start)):
            if op.repeat_param is not None:
                repeat = tasks[op.id].repeat
                repeats[op.repeat_param] = min(repeat, repeats.get(op.repeat_param, repeat))
        for bd in (bd for op in tasks.values() for bd in op.bds):
            for what, name in (("offset", bd.offset_param), ("length", bd.length_param)):
                if name is not None:
                    (addr if what == "offset" else length).add(name)
                    uses.setdefault(name, []).append((what, bd))
    if clash := core & addr | repeats.keys() & (core | addr | length):
        raise ValueError(f"parameters that are both a BD's offset and read by cores, or a repeat count and something "
                         f"else: {sorted(clash)}")

    out: list[M.Param] = []
    index = 0
    for p in module.params:
        if p.name not in core | addr | length | repeats.keys():  # (declared, but nothing reads it: no slot)
            out.append(replace(p, kind="core"))
            continue
        kind = "addr" if p.name in addr or (p.name in length and p.name not in core) else "core"
        lo, hi, multiple = INT32_MIN, INT32_MAX, 1
        ends: dict[tuple[str, int], int] = {}  # (offset parameter, step) -> the most both together may reach
        if p.name in repeats:
            kind, lo, hi = "repeat", 0, repeats[p.name]
        for what, bd in uses.get(p.name, ()):
            same = bd.offset_param is not None and bd.offset_param == bd.length_param
            item = bd.type.item_bytes
            last, step = _extent(bd)
            room = bd.type.elements - 1 - last
            if what == "offset":
                lo = max(lo, -bd.offset)
                hi = min(hi, room // (1 + (step if same else 0)))
                if item % 4:  # (a shim BD's address counts words)
                    multiple = math.lcm(multiple, 4 // math.gcd(4, item))
            else:
                lo = max(lo, 0)
                unit_words = (bd.length_unit or 0) * item // 4
                if unit_words < 1:
                    raise ValueError(f"{p.name}: the length of a shim BD in units of {(bd.length_unit or 0) * item} bytes, no "
                                     "whole words")
                hi = min(hi, (SHIM_BD_MAX_WORDS - bd.length * item // 4) // unit_words)
                if kind == "core":
                    hi = min(hi, (1 << 29) - 1)  # (its core reads the word, 4 times the value, as signed)
                if not same and step > 0:
                    hi = min(hi, room // step)
                    if bd.offset_param is not None:
                        key = bd.offset_param, step
                        ends[key] = min(room, ends.get(key, room))
        bounded = (lo, hi) != (INT32_MIN, INT32_MAX)
        out.append(replace(p, kind=kind, index=index, min=lo if bounded else None, max=hi if bounded else None,
                           multiple=multiple if multiple > 1 else None,
                           joint=[(offset, step, end) for (offset, step), end in ends.items()]))
        index += 1
    if index > MAX_PARAMS:
        raise NotImplementedError(f"{index} parameters that commands read: the firmware's table has {MAX_PARAMS}")
    return out


# --- a device ---------------------------------------------------------------------------------------------------------


class _Device:
    """The pools, ends and routes of a split-stage device: their buffers, locks, channels and chains."""

    def __init__(self, d: M.Device) -> None:
        self.d = d
        self.pools = {p.name: p for p in d.pools}
        self.ends: dict[str, End] = {e.name: e for e in (*d.dma_ends, *d.route_ends)}
        self.sources = {r.source for r in d.routes}
        self.packet: dict[str, int] = {}  # end -> its route's packet id
        for r in d.routes:
            if r.packet is not None:
                self.packet |= dict.fromkeys((r.source, *r.dests), r.packet)
        self.programmed: dict[str, int] = {}  # route end -> the BDs of the chains and tasks the design writes for it
        for name, bds in (*((c.channel, c.bds) for c in d.chains), *((op.end, op.bds) for op in _tasks(d))):
            if isinstance(name, str):
                self.programmed[name] = self.programmed.get(name, 0) + len(bds)
        self.buffers: list[M.Buffer] = []
        self.locks: list[M.Lock] = []
        self.pool_buffers: dict[str, list[str]] = {}
        self.pool_locks: dict[str, dict[str, tuple[str, str]]] = {}  # pool -> segment -> (its free, its filled objects)
        for p in d.pools:
            self._allocate(p)
        self.channel = self._assign_channels()

    def _allocate(self, p: M.Pool) -> None:
        """A pool's buffers and locks."""
        base = p.name.removesuffix("__pool")
        names = p.buffers
        if names is None:
            kind = M.MemType((p.depth * p.type.elements,), p.type.dtype) if p.contiguous else p.type
            made = [M.Buffer(f"{base}__buf{i}", p.tile, kind) for i in range(1 if p.contiguous else p.depth)]
            self.buffers += made
            names = [b.name for b in made]
        self.pool_buffers[p.name] = names
        pairs = self.pool_locks[p.name] = {}
        for i, s in enumerate(p.segments):
            if s.produce is not None and s.consume is not None:
                pairs[s.name] = s.produce, s.consume
                continue
            if s.produce is not None or s.consume is not None:
                raise NotImplementedError(f"{p.name}: a segment with one lock of its own")
            free, filled = pairs[s.name] = f"{base}__free{i}", f"{base}__filled{i}"
            self.locks += [M.Lock(free, p.tile, p.depth * (p.repeat or 1)), M.Lock(filled, p.tile, 0)]

    def _segments(self, end: M.DmaEnd) -> list[M.Segment]:
        segments = self.pools[end.pool].segments
        return segments if end.segments is None else [s for n in end.segments for s in segments if s.name == n]

    # --- DMA channels

    def _direction(self, end: End) -> str:
        fills = end.role == "fill" if isinstance(end, M.DmaEnd) else end.name not in self.sources
        return M.S2MM if fills else M.MM2S

    def _descriptors(self, end: M.DmaEnd) -> tuple[int, int]:
        """(descriptors of one pass over the pool, passes each is read)."""
        pool = self.pools[end.pool]
        count = 1 if pool.contiguous else pool.depth * len(self._segments(end))
        return count, (pool.repeat or 1) if end.role == "drain" else 1

    def _bds(self, end: End) -> int:
        """The BD ids an end takes (a pool's single descriptor repeats in hardware)."""
        if isinstance(end, M.RouteEnd):
            return self.programmed.get(end.name, 0)
        count, passes = self._descriptors(end)
        return count if count == 1 else count * passes

    def _assign_channels(self) -> dict[str, int]:
        """Each DMA end's and route end's channel."""
        used: dict[tuple[M.Tile, str, int], str] = {}  # -> "packet": its packet-switched ends may share it
        room: dict[tuple[M.Tile, range], int] = {}  # free BD ids
        for f in self.d.packet_flows:  # (streams the design connects itself)
            for direction, ends in ((M.MM2S, [f.source]), (M.S2MM, f.dests)):
                used |= {(tile, direction, index): "packet" for tile, port, index in ends if port == "DMA"}

        def free_ids(tile: M.Tile, channel: int, take: int = 0) -> int:
            ids = bd_ids(tile, channel)
            left = room[tile, ids] = room.get((tile, ids), len(ids)) - take
            return left

        numbered = {(c.tile, c.dir, c.channel) for c in self.d.chains if isinstance(c.channel, int)}
        for c in self.d.chains:
            if isinstance(c.channel, int):
                free_ids(c.tile, c.channel, len(c.bds))
        out: dict[str, int] = {}
        pending: list[End] = []

        def take(end: End, channel: int) -> None:
            out[end.name] = channel
            used[end.tile, self._direction(end), channel] = "packet" if end.name in self.packet else "circuit"
            if end.tile[1]:
                left = free_ids(end.tile, channel, self._bds(end))
                if left < 0:
                    raise ValueError(f"{end.name}: tile {end.tile} is out of BD ids for channel {channel}")

        for end in self.ends.values():
            if end.channel is None:
                pending.append(end)
                continue
            taken = used.get((end.tile, self._direction(end), end.channel))
            if end.channel >= _channels(end.tile) or (
                    taken is not None and not (taken == "packet" and end.name in self.packet)):
                raise ValueError(f"{end.name}: channel {end.channel} of tile {end.tile} is taken or missing")
            if isinstance(end, M.DmaEnd) and any(
                    isinstance(o, M.DmaEnd) and o.tile == end.tile and self._direction(o) == self._direction(end)
                    and out.get(o.name) == end.channel for o in self.ends.values()):
                raise ValueError(f"{end.name}: channel {end.channel} of tile {end.tile} runs another pool's descriptors")
            take(end, end.channel)
        for end in sorted(pending, key=lambda e: -self._bds(e)):
            direction = self._direction(end)
            free = [c for c in range(_channels(end.tile))
                    if (end.tile, direction, c) not in used and (end.tile, direction, c) not in numbered]
            if not free:
                raise ValueError(f"{end.name}: tile {end.tile} is out of {direction} channels")
            take(end, max(free, key=lambda c: free_ids(end.tile, c)))
        return out

    # --- streams, tasks, DMA chains, core ends

    def flows(self) -> tuple[list[M.Flow], list[M.PacketFlow]]:
        """The routes between channels: circuit-switched, packet-switched."""
        circuits: dict[tuple[M.Channel, M.Channel], None] = {(f.source, f.dest): None for f in self.d.flows}
        packets = [replace(f) for f in self.d.packet_flows]

        def at(name: str) -> M.Channel:
            end = self.ends[name]
            return end.tile, "DMA", self.channel[name]

        for r in self.d.routes:
            if r.packet is not None:
                packets.append(M.PacketFlow(r.packet, at(r.source), [at(name) for name in r.dests]))
            else:
                circuits |= {(at(r.source), at(name)): None for name in r.dests}
        return [M.Flow(*ends) for ends in circuits], packets

    def task_ends(self) -> list[M.TaskEnd]:
        names = dict.fromkeys(op.end for op in _tasks(self.d))
        return [M.TaskEnd(n, self.ends[n].tile, self._direction(self.ends[n]), self.channel[n]) for n in names]

    def _chain(self, end: M.DmaEnd) -> M.Chain:
        """The chain of a pool's end: a BD per object and segment, each as often as it is read."""
        pool, drains = self.pools[end.pool], end.role == "drain"
        count, passes = self._descriptors(end)
        walks, pads = end.walks or [], end.pads or []
        bds = []
        for buffer in self.pool_buffers[pool.name]:
            for i, s in enumerate(self._segments(end)):
                free, filled = self.pool_locks[pool.name][s.name]
                walk, pad = walks[i] if i < len(walks) else None, pads[i] if i < len(pads) else None
                if pool.contiguous and (walk is not None or pad is not None or len(pool.segments) > 1
                                        or pool.repeat not in (None, 1)):
                    raise NotImplementedError(f"{end.name}: a walk over a contiguous pool, or one with segments or repeats")
                length = s.size
                if pad is not None:
                    if walk is None or not drains:
                        raise NotImplementedError(f"{end.name}: padding without a walk, or on the filling side")
                    length = math.prod(size + before + after for (size, _), (before, after) in zip(walk, pad))
                bd = M.Bd(buffer, s.offset, length, walk if pad is not None else _normalized(walk, length), pad,
                          acquire=(filled if drains else free, 1 if drains else pool.repeat or 1, True),
                          release=(free if drains else filled, 1 if drains else pool.repeat or 1),
                          iteration=(pool.depth, pool.type.elements, 0) if pool.contiguous and pool.depth > 1 else None,
                          packet=(0, self.packet[end.name]) if drains and end.name in self.packet else None)
                bds += [replace(bd) for _ in range(1 if count == 1 else passes)]
        for i, bd in enumerate(bds):
            bd.next = (i + 1) % len(bds)
        return M.Chain(end.tile, self._direction(end), self.channel[end.name], bds, passes - 1 if count == 1 else 0)

    def chains(self) -> list[M.Chain]:
        """The DMA channels' programs: the design's own, then the pools'; their BDs with ids."""
        out = []
        for c in self.d.chains:
            channel = self.channel[c.channel] if isinstance(c.channel, str) else c.channel
            bds = [replace(bd, walk=bd.walk if bd.pad is not None else _normalized(bd.walk, bd.length)) for bd in c.bds]
            out.append(M.Chain(c.tile, c.dir, channel, bds, c.repeat))
        out += [self._chain(e) for e in self.d.dma_ends]
        programs: set[tuple[M.Tile, str, int | str]] = set()
        used: set[tuple[M.Tile, int]] = set()
        for c in out:
            if (key := (c.tile, c.dir, c.channel)) in programs:
                raise ValueError(f"tile {c.tile}: two chains on {c.dir} {c.channel}")
            programs.add(key)
            for i in (bd.id for bd in c.bds if bd.id is not None):
                if i not in bd_ids(c.tile, int(c.channel)) or (c.tile, i) in used:
                    raise ValueError(f"tile {c.tile}: BD {i} of {c.dir} {c.channel} is taken or out of its reach")
                used.add((c.tile, i))
        for c in out:
            for bd in c.bds:
                if bd.id is None:
                    free = next((i for i in bd_ids(c.tile, int(c.channel)) if (c.tile, i) not in used), None)
                    if free is None:
                        raise ValueError(f"tile {c.tile}: out of BD ids for channel {c.channel}")
                    bd.id = free
                    used.add((c.tile, free))
        return out

    def ports(self) -> list[M.Port]:
        out = []
        for e in self.d.core_ends:
            pool = self.pools[e.pool]
            if len(pool.segments) != 1 or pool.repeat not in (None, 1) or pool.contiguous:
                raise NotImplementedError(f"{e.name}: a core end of a segmented, repeating or contiguous pool")
            free, filled = self.pool_locks[pool.name][pool.segments[0].name]
            take, give = (free, filled) if e.role == "fill" else (filled, free)
            out.append(M.Port(e.name, e.tile, list(self.pool_buffers[pool.name]), take, give))
        return out

    def sequence(self, seq: M.Sequence, preamble: list[M.Op] | None) -> M.Sequence:
        """``preamble``: what writes the parameters, where the design synchronizes them (else first)."""
        synced = sum(isinstance(op, M.SyncParams) for op in seq.body)
        if synced > 1 or (synced and preamble is None):
            raise ValueError(f"{seq.name}: parameters synchronized twice, or without parameters")
        body: list[M.Op] = [] if synced or preamble is None else list(preamble)
        for op in seq.body:
            if isinstance(op, M.SyncParams):
                body += preamble or []
            elif isinstance(op, M.Configure):
                packet = self.packet.get(op.end) if op.end in self.sources else None
                body.append(replace(op, bds=[
                    replace(bd, packet=(0, packet)) if packet is not None and bd.packet is None else replace(bd)
                    for bd in op.bds]))
            else:
                body.append(replace(op))
        return M.Sequence(seq.name, list(seq.args), body)


def _normalized(walk: list[tuple[int, int]] | None, length: int) -> list[tuple[int, int]] | None:
    """A walk of ``length`` elements without its dimensions of size 1 (None: what is left is one run of memory)."""
    if walk is None:
        return None
    if length != math.prod(s for s, _ in walk):
        raise ValueError(f"a BD of {length} elements with the walk {walk}")
    kept = [d for d in walk if d[0] != 1]
    return None if _contiguous(kept) else kept


def _check_port_use(body: list[M.Statement], held: dict[str, int], core: M.Tile) -> None:
    """A core releases what it holds, and a loop or a branch leaves what it holds as it found it."""
    for s in body:
        if isinstance(s, M.Acquire):
            if len(s.objects) <= held.get(s.end, 0):
                raise ValueError(f"core {core}: acquires {len(s.objects)} of {s.end}, holds {held.get(s.end, 0)}")
            held[s.end] = len(s.objects)
        elif isinstance(s, M.Release):
            held[s.end] = held.get(s.end, 0) - s.count
            if held[s.end] < 0:
                raise ValueError(f"core {core}: releases {s.count} of {s.end}, holds {held[s.end] + s.count}")
        elif isinstance(s, M.For | M.Forever | M.If):
            for branch in ((s.then, s.orelse) if isinstance(s, M.If) else (s.body,)):
                inner = dict(held)
                _check_port_use(branch, inner, core)
                if any(inner[end] != held.get(end, 0) for end in inner):
                    raise ValueError(f"core {core}: a loop or branch that changes what the core holds")


def _lowered_body(body: list[M.Statement], buffer: dict[str, str]) -> list[M.Statement]:
    """``body`` with its parameters read from ``buffer`` (parameter -> its buffer)."""
    out: list[M.Statement] = []
    for s in body:
        if isinstance(s, M.ReadParam):
            word = s.var + "_word"
            out += [M.Let(word, "load", ["@" + buffer[s.param], 0]), M.Let(s.var, "shr", [word, 2])]
        elif isinstance(s, M.For | M.Forever):
            out.append(replace(s, body=_lowered_body(s.body, buffer)))
        elif isinstance(s, M.If):
            out.append(M.If(s.cond, _lowered_body(s.then, buffer), _lowered_body(s.orelse, buffer)))
        else:
            out.append(replace(s))
    return out


def _lock_ids(locks: list[M.Lock]) -> None:
    used: dict[M.Tile, set[int | None]] = {}
    for lock in locks:
        used.setdefault(lock.tile, set()).add(lock.id)
    for lock in locks:
        if lock.id is None:
            taken = used[lock.tile]
            lock.id = next(i for i in range(len(taken) + 1) if i not in taken)
            taken.add(lock.id)
    seen: dict[tuple[M.Tile, int | None], str] = {}
    for lock in locks:
        other = seen.setdefault((lock.tile, lock.id), lock.name)
        if other != lock.name:
            raise ValueError(f"locks {other} and {lock.name} of tile {lock.tile} have the id {lock.id}")
        if lock.id is not None and not 0 <= lock.id < (MEM_LOCKS if lock.tile[1] == MEM else LOCKS):
            raise ValueError(f"lock {lock.name}: tile {lock.tile} has no lock {lock.id}")
        if not 0 <= lock.init <= MAX_LOCK:
            raise ValueError(f"lock {lock.name} of tile {lock.tile} starts at {lock.init}: a lock holds 0 .. {MAX_LOCK}")


def _device(d: M.Device, params: list[M.Param], token_columns: list[int]) -> M.Device:
    if d.task_ends or d.ports or d.switchboxes:
        raise ValueError(f"{d.name}: not a split-stage device")
    x = _Device(d)

    # the parameters the cores read: a buffer per (core, parameter), a lock per core that waits for them
    index = {p.name: p.index for p in params}
    param_buffers: list[M.Buffer] = []
    syncs: list[M.Lock] = []
    writes: list[M.Op] = []
    cores: list[M.Core] = []
    for c in d.cores:
        _check_port_use(c.body, {}, c.tile)
        at = f"{c.tile[0]}_{c.tile[1]}"
        own = {s.param: f"__param_{s.param}_{at}" for s in M.statements(c.body) if isinstance(s, M.ReadParam)}
        body = _lowered_body(c.body, own)
        for param, name in own.items():
            param_buffers.append(M.Buffer(name, c.tile, PARAM_TYPE))
            writes += [M.WriteBuffer(name, 0, 0), M.AddFromScratchpad(name, 0, index[param] or 0)]
        if own:
            syncs.append(M.Lock(f"__params_{at}", c.tile, 0))
            body.insert(0, M.UseLock(syncs[-1].name, "acquire_eq", 1))
        cores.append(replace(c, body=body))
    preamble: list[M.Op] | None = None
    used = (writes or any(bd.offset_param is not None or bd.length_param is not None
                          for op in _tasks(d) for bd in op.bds)
            or any(isinstance(op, M.Start) and op.repeat_param is not None for s in d.sequences for op in s.body))
    if used:
        slots = 1 + max(i for i in index.values() if i is not None)
        preamble = [M.CreateScratchpad(4 * slots), *writes, *(M.SetLock(lock.name, 1) for lock in syncs)]

    locks = [*x.locks, *syncs, *(replace(lock) for lock in d.locks)]
    _lock_ids(locks)
    tiles = [(c, 0) for c in token_columns if (c, 0) not in d.tiles] + d.tiles
    if missing := {item.tile for item in (*x.buffers, *x.ends.values(), *locks)} - set(tiles):
        raise ValueError(f"{d.name}: pools, ends or locks on tiles the device does not declare: {sorted(missing)}")
    flows, packet_flows = x.flows()
    task_ends = x.task_ends()
    awaited = {op.end for op in _tasks(d) if op.token}
    controllers = [((c, 0), SHIM_CONTROLLER) for c in token_columns]
    controllers += [(t, MEM_CONTROLLER) for t in sorted({e.tile for e in task_ends if e.name in awaited and e.tile[1]})]
    packet_flows += [M.PacketFlow(ident, (tile, "TileControl", 0), [((tile[0], 0), "South", 0)], True, True)
                     for tile, ident in controllers]
    return M.Device(
        d.name, tiles=tiles, buffers=[*x.buffers, *param_buffers, *(replace(b) for b in d.buffers)], locks=locks,
        flows=flows, packet_flows=packet_flows, chains=x.chains(), task_ends=task_ends, functions=dict(d.functions),
        cores=cores, ports=x.ports(), sequences=[x.sequence(s, preamble) for s in d.sequences],
        shared_receivers=d.shared_receivers)


def lower(module: M.Module) -> M.Module:
    """The symbols stage of a split-stage module (which is left as it is)."""
    params = _params(module)
    token_columns = sorted({t[0] for d in module.devices for t in d.tiles if t[1] == 0})
    return M.Module([_device(d, params, token_columns) for d in module.devices], params, module.main)

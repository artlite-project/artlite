"""Runtime sequences as control-program operations (``ops``): ``sequence_ops`` for one sequence of a device,
``main_program`` for a library's whole run. The input is the addresses stage of the model.

- **BD ids**: a ``Configure`` takes the lowest free ids of its channel (``lower.bd_ids``; on a memory tile those its static
  chains leave), one per BD in chain order. They return at ``Free``, or at the ``Await`` of the task itself once a token
  on its channel shows it finished. Each sequence, and each entry of a library (its configuration resets the array),
  starts with all of them free. A task whose repeat count is a parameter starts at a multiple of 4, which the other
  tasks of such a sequence take last: the firmware clears the low 2 bits of the word it adds to a register.
- **A shim BD**: a block write of its 8 words with the buffer offset in bytes, the address patch with the host argument,
  then the updates that add scratchpad parameters to the offset and the length. The outermost of its four dimensions is
  the BD's iteration; one run of memory needs no step fields, only the length.
- **A walk that no BD holds as written** (``shim_walk``: a stride of 0 inside it, a dimension of more than 1023) becomes
  another walk of the same words in one BD: dimensions merged or factored, a repeated read as further runs of the task.
  A walk that has none raises: the design splits it.
- **A start**: a queue push (BD id, repeat count, token bit), with the tile's controller id written to the channel
  first where the push asks for a token. Each channel's queue holds 4 pushes: where nothing proves a free slot (an
  await's token shows that the oldest token push and everything before it are done), a poll of the channel's queue size
  precedes the push. A library's entries share that proof state: the queues are not reset between them.
- **A fused program** (``main_program``): the scratchpad once, then the entries' sequences, their arguments as (argument
  of main, byte offset). Before an entry whose device is not the configured one (a library: before every entry) a PDI
  load that resets the array (ids 2 and 1 in turn: the firmware skips a load of the PDI it loaded last) and the
  device's configuration; an odd number of them ends with one more load of the other id, so that the next run's first
  load is not skipped. With ``model.Main.expand`` False the firmware configures the array from the device's own PDI,
  and skips that where it is the loaded one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import model as M
from .config import SwitchUse, bd_words, channel_control
from .lower import bd_ids
from .ops import (
    UPDATE_INCR,
    UPDATE_MUL,
    Block,
    LoadPdi,
    Mask,
    Op,
    Patch,
    Poll,
    Scratchpad,
    Sync,
    Update,
    Write,
    address,
)

__all__ = ["QueueState", "main_program", "pdi_ids", "sequence_ops"]

QUEUE_DEPTH = 4  # (pushes of one channel's task queue)
MAX_REPEAT = 255
MAX_ITERATION = 64
MAX_WRAP = 1023  # (the largest size of a shim BD's two inner dimensions)
MAX_STEP = 1 << 20  # (words)
BD_STRIDE = 0x20
BD_BASE = {0: 0x1D000, 1: 0xA0000}  # (by row)
STATUS = {(0, M.S2MM): 0x1D220, (0, M.MM2S): 0x1D228, (1, M.S2MM): 0xA0660, (1, M.MM2S): 0xA0680}  # + 4 * channel
QUEUE_SIZE_SHIFT = 20  # (of the queue size in the status register)
CORE_LOCK_BASE = 0x1F000
CONTROLLER_MASK = 0x1F00
BURST_512 = 3  # (the longest shim burst)
AXCACHE = 2
FIRMWARE_ARGS = 5  # (the arguments whose addresses the firmware translates to the array's for a sequence on its own)
DDR_OFFSET = 0x80000000  # (what a host address of any other needs)


# --- the queue proof state --------------------------------------------------------------------------------------------


Channel = tuple[M.Tile, str, int]  # (tile, direction, channel)


@dataclass
class _Queue:
    pushes: list[bool] = field(default_factory=list)  # oldest first; True: a token that an await may be credited with
    unknown_tokens: bool = False  # a poll dropped a token push: no later await proves anything
    tasks: list[_Task] = field(default_factory=list)  # the pushed tasks not yet retired by an await, oldest first


@dataclass
class QueueState:
    """What is known of the channels' task queues; pass one object to the sequences of one program."""

    channels: dict[Channel, _Queue] = field(default_factory=dict)

    def of(self, channel: Channel) -> _Queue:
        return self.channels.setdefault(channel, _Queue())


@dataclass(eq=False)
class _Task:
    """A configured DMA task of the sequence in hand."""

    configure: M.Configure
    end: M.TaskEnd
    ids: list[int]
    last_start: int  # (position in the sequence of its last ``Start``)
    runs: int  # how often a push runs its chain
    started: int = 0  # pushes not yet retired
    released: bool = False  # its ids went back

    @property
    def channel(self) -> Channel:
        return self.end.tile, self.end.dir, self.end.channel


# --- a shim BD --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShimWalk:
    """What a shim BD walks, in words: ``dims`` ((size, step), outermost first, at most three; none: one run of memory),
    ``iteration`` (size, step) from run to run (None: none), the ``length`` of a run, and how often its task ``runs`` it
    (None: as the task says)."""

    dims: tuple[tuple[int, int], ...]
    iteration: tuple[int, int] | None
    length: int
    runs: int | None = None


def _fit(dims: list[tuple[int, int]]) -> tuple[tuple[int, int], ...] | None:
    """``dims`` as at most three dimensions of a shim BD (none: one run of memory), or None: they do not fit."""
    out: list[tuple[int, int]] = []  # (innermost first)
    for size, step in reversed(dims):
        if size == 1:
            continue
        if step == 0:
            return None
        if out and step == out[-1][0] * out[-1][1]:  # (goes on where the inner one ends)
            size, step = size * out[-1][0], out.pop()[1]
        out.append((size, step))
    if not out or (len(out) == 1 and out[0][1] == 1):
        return ()
    split: list[tuple[int, int]] = []
    for size, step in out:
        while len(split) < 2 and size > MAX_WRAP:  # (the outermost has no size field: the length ends it)
            inner = next((f for f in range(MAX_WRAP, 1, -1) if size % f == 0 and step * f <= MAX_STEP), None)
            if inner is None:
                return None
            split.append((inner, step))
            size, step = size // inner, step * inner
        if size > 1 or not split:
            split.append((size, step))
    return tuple(split[::-1]) if len(split) <= 3 and all(step <= MAX_STEP for _, step in split) else None


def shim_walk(bd: M.SeqBd, *, runs: int, alone: bool) -> ShimWalk:
    """The walk of ``bd`` in a task that runs its chain ``runs`` times; ``alone``: the chain's only BD, whose task may
    run it another number of times."""
    item = bd.type.item_bytes
    what = f"a shim transfer of {bd.length} {bd.type.dtype} (sizes {bd.sizes}, strides {bd.strides})"

    def words(elements: int) -> int:
        if elements * item % 4:
            raise ValueError(f"{what}: {elements} elements are no whole words")
        return elements * item // 4

    length = words(bd.length)
    if bd.sizes is None or bd.strides is None:
        return ShimWalk((), None, length)
    if bd.strides[-1] == 1:
        inner = (words(bd.sizes[-1]), 1)
    elif item == 4:
        inner = (bd.sizes[-1], bd.strides[-1])
    else:
        raise NotImplementedError(f"{what}: a step inside a word, or of several")
    dims = [*((s, words(t) if s > 1 else 0) for s, t in zip(bd.sizes[:-1], bd.strides[:-1])), inner]
    outer, one_run = dims[:-3], dims[-3:]
    if len(outer) > 1:
        raise NotImplementedError(f"{what}: {len(dims)} dimensions")
    if bd.length_param is None and math.prod(s for s, _ in one_run) != length:
        raise ValueError(f"{what}: its length is not its walk's")
    iteration = next(((s, t) for s, t in outer if s > 1 and t), None)
    fit = _fit(one_run)
    if bd.length_param is not None and fit is not None and fit != ():
        # (the length a parameter adds goes on in the outermost dimension)
        fit = (*fit[:1], *[(1, 1)] * (3 - len(fit)), *fit[1:]) if len(fit) > 1 else None
    if fit is not None and (iteration is None or (iteration[0] <= MAX_ITERATION and iteration[1] <= MAX_STEP)):
        return ShimWalk(fit, iteration, length)
    if not alone or bd.length_param is not None or runs != math.prod(s for s, _ in outer):
        raise NotImplementedError(f"{what} fits no BD of its task as written")
    rest = [d for d in dims if d[0] > 1]
    repeats = 1
    while rest and rest[0][1] == 0:
        repeats *= rest.pop(0)[0]
    if (fit := _fit(rest)) is not None:
        return ShimWalk(fit, None, length * runs // repeats, repeats)
    if repeats == 1 and rest[0][0] <= MAX_ITERATION and rest[0][1] <= MAX_STEP and (fit := _fit(rest[1:])) is not None:
        return ShimWalk(fit, rest[0], length * runs // rest[0][0], rest[0][0])
    raise NotImplementedError(f"{what} fits no BD: the design has to split it")


def shim_bd_words(walk: ShimWalk, *, offset: int, next_id: int | None, packet: tuple[int, int] | None) -> list[int]:
    """The 8 registers of a shim BD (``offset`` in bytes: the address patch overwrites it)."""
    def bits(value: int, width: int, shift: int, *, what: str) -> int:
        if not 0 <= value < 1 << width:
            raise NotImplementedError(f"a shim BD with {what} {value} ({walk})")
        return value << shift

    w = [walk.length, offset, 0, 0, BURST_512 << 30, AXCACHE << 24, 0, 1 << 25]  # (word 7: valid)
    if packet is not None:
        w[2] = 1 << 30 | bits(packet[1], 5, 19, what="packet id") | bits(packet[0], 3, 16, what="packet type")
    if walk.iteration is not None:
        runs, step = walk.iteration
        w[6] = bits(runs - 1, 6, 20, what="iterations") | bits(step - 1, 20, 0, what="iteration step")
    if next_id is not None:
        w[7] |= next_id << 27 | 1 << 26
    if walk.dims:
        (_, t2), (s1, t1), (s0, t0) = [*[(1, 1)] * (3 - len(walk.dims)), *walk.dims]
        w[3] = bits(s0, 10, 20, what="d0 size") | bits(t0 - 1, 20, 0, what="d0 step")
        w[4] |= bits(s1, 10, 20, what="d1 size") | bits(t1 - 1, 20, 0, what="d1 step")
        w[5] |= bits(t2 - 1, 20, 0, what="d2 step")
    return w


# --- a sequence -------------------------------------------------------------------------------------------------------


class _Lowering:
    """One sequence of ``device``."""

    def __init__(self, device: M.Device, sequence: M.Sequence, *, params: Sequence[M.Param],
                 args: Sequence[tuple[int, int]] | None, state: QueueState) -> None:
        self.device, self.sequence, self.state = device, sequence, state
        self.params = {p.name: p for p in params}
        self.args = args if args is not None else [
            (i, DDR_OFFSET if i >= FIRMWARE_ARGS else 0) for i in range(len(sequence.args))]
        if len(self.args) != len(sequence.args):
            raise ValueError(f"{device.name}.{sequence.name} takes {len(sequence.args)} arguments")
        self.ends = {e.name: e for e in device.task_ends}
        self.buffers = {b.name: b for b in device.buffers}
        self.locks = {lock.name: lock for lock in device.locks}
        self.controllers = {p.source[0]: p.id for p in device.packet_flows if p.source[1] == "TileControl"}
        self.tasks: dict[int, _Task] = {}
        self.used: dict[M.Tile, set[int]] = {}  # (BD ids in use, by tile)
        for c in device.chains:
            self.used.setdefault(c.tile, set()).update(bd.id for bd in c.bds if bd.id is not None)
        self.pending: dict[_Task, None] = {}  # (awaited, not yet known to have finished; in order)
        self.last_start = {op.id: i for i, op in enumerate(sequence.body) if isinstance(op, M.Start)}
        self.counted = {op.id for op in sequence.body if isinstance(op, M.Start) and op.repeat_param is not None}
        self.switches = SwitchUse(device)
        self.out: list[Op] = []

    def run(self) -> list[Op]:
        for position, op in enumerate(self.sequence.body):
            match op:
                case M.Configure():
                    self.configure(op)
                case M.Start():
                    self.start(op)
                case M.Await():
                    self.await_(op, position)
                case M.Free():
                    task = self.tasks[op.id]
                    if not task.released:
                        self.release(task)
                    self.pending.pop(task, None)
                case M.WriteBuffer():
                    self.out.append(Write(self.word(op.buffer, op.offset), op.value & 0xFFFFFFFF))
                case M.AddFromScratchpad():
                    self.out.append(Update(self.word(op.buffer, op.offset), op.index, UPDATE_INCR, 0))
                case M.SetLock():
                    lock = self.locks[op.lock]
                    col, row = lock.tile
                    if row < 2 or lock.id is None:
                        raise NotImplementedError(f"SetLock of {lock}: only core tiles' locks, with their id")
                    self.out.append(Write(address(col, row, CORE_LOCK_BASE + 0x10 * lock.id), op.value))
                case M.Write32():
                    self.switches.check(at := _absolute(op), op.value)
                    self.out.append(Write(at, op.value & 0xFFFFFFFF))
                case M.MaskWrite32():
                    self.switches.check(at := _absolute(op), op.value)
                    self.out.append(Mask(at, op.value & 0xFFFFFFFF, op.mask & 0xFFFFFFFF))
                case M.MaskPoll():
                    self.out.append(Poll(_absolute(op), op.value & 0xFFFFFFFF, op.mask & 0xFFFFFFFF))
                case M.Sync():
                    self.sync(op.tile, op.dir, op.channel)
                case M.CreateScratchpad():
                    self.out.append(Scratchpad(op.size))
                case _:
                    raise NotImplementedError(f"runtime sequence operation {type(op).__name__}")
        return self.out

    def word(self, name: str, offset: int) -> int:
        buffer = self.buffers[name]
        if buffer.tile[1] < 2:
            raise NotImplementedError(f"a write to {name}: only core tiles' buffers")
        if buffer.address is None or offset % 4:
            raise ValueError(f"no word at {name}+{offset}: {buffer}")
        return address(*buffer.tile, buffer.address + offset)

    def sync(self, tile: M.Tile, direction: str, channel: int) -> None:
        self.out.append(Sync(*tile, int(direction == M.MM2S), channel))

    # --- tasks

    def configure(self, op: M.Configure) -> None:
        if op.id in self.tasks:
            raise ValueError(f"task {op.id} configured twice")
        end = self.ends[op.end]
        used = self.used.setdefault(end.tile, set())
        free = [i for i in bd_ids(end.tile, end.channel) if i not in used]
        if self.counted:  # (a multiple of 4 first, or last: the module docstring)
            fours, others = [i for i in free if i % 4 == 0], [i for i in free if i % 4]
            free = fours[:1] + others if op.id in self.counted else others + fours
        free = free[:len(op.bds)]
        if len(free) < len(op.bds) or op.id in self.counted and free[0] % 4:
            raise ValueError(f"no free BD id on tile {end.tile} in {self.device.name}.{self.sequence.name}")
        used.update(free)
        task = self.tasks[op.id] = _Task(op, end, free, self.last_start.get(op.id, -1), op.repeat + 1)
        for bd, bd_id in zip(op.bds, free):
            next_id = None if bd.next is None else free[bd.next]
            if end.tile[1] == 0:
                self.shim_bd(bd, bd_id, next_id=next_id, task=task)
            else:
                self.mem_bd(bd, bd_id, next_id=next_id, tile=end.tile)

    def shim_bd(self, bd: M.SeqBd, bd_id: int, *, next_id: int | None, task: _Task) -> None:
        if bd.arg is None or bd.iteration or bd.acquire or bd.release:
            raise NotImplementedError("a shim BD of a buffer, or with an iteration of its own or locks")
        walk = shim_walk(bd, runs=task.runs, alone=len(task.ids) == 1)
        if walk.runs is not None:
            task.runs = walk.runs
        register = address(*task.end.tile, BD_BASE[0] + BD_STRIDE * bd_id)
        item = bd.type.item_bytes
        arg, base = self.args[bd.arg]
        words = shim_bd_words(walk, offset=bd.offset * item, next_id=next_id, packet=bd.packet)
        self.out.append(Block(register, np.array(words, np.uint32)))
        if bd.offset * item % 4:
            raise ValueError(f"a host buffer offset of {bd.offset * item} bytes")
        self.out.append(Patch(register + 4, arg, base + bd.offset * item))
        if bd.offset_param is not None:  # (register += parameter * bytes of an element)
            self.out.append(Update(register + 4, self.index(bd.offset_param), UPDATE_MUL, item))
        if bd.length_param is not None:  # (register, in words, += parameter * words of a unit)
            unit = (bd.length_unit or 0) * item
            if not unit or unit % 16 or bd.length * item % 16:
                raise NotImplementedError(f"length parameter with a unit of {unit} bytes and length {bd.length}")
            scale = 16 if self.params[bd.length_param].kind == "core" else 4  # (a core's parameter holds n << 2)
            self.out.append(Update(register, self.index(bd.length_param), UPDATE_MUL, unit // scale))

    def mem_bd(self, bd: M.SeqBd, bd_id: int, *, next_id: int | None, tile: M.Tile) -> None:
        if tile[1] != 1 or bd.buffer is None or bd.offset_param is not None or (
                bd.length_param is not None):
            raise NotImplementedError(f"a task's BD on tile {tile}: of {bd.buffer}, with parameters or on a core tile")
        walk = None if bd.sizes is None or bd.strides is None else list(zip(bd.sizes, bd.strides))
        words = bd_words(tile, M.Bd(bd.buffer, bd.offset, bd.length, walk, None, bd.acquire, bd.release,
                                    packet=bd.packet, iteration=bd.iteration),
                         next_id=next_id, buffers=self.buffers, locks=self.locks)
        self.out.append(Block(address(*tile, BD_BASE[1] + BD_STRIDE * bd_id), np.array(words, np.uint32)))

    def index(self, name: str) -> int:
        index = self.params[name].index
        if index is None:
            raise ValueError(f"parameter {name} has no index")
        return index

    def start(self, op: M.Start) -> None:
        task = self.tasks[op.id]
        if task.released:
            raise ValueError(f"task {op.id} started after its BD ids went back")
        tile, direction, channel = task.channel
        queue = self.state.of(task.channel)
        if len(queue.pushes) >= QUEUE_DEPTH:  # wait for a free slot
            status = address(*tile, STATUS[tile[1], direction] + 4 * channel)
            self.out.append(Poll(status, 0, QUEUE_DEPTH << QUEUE_SIZE_SHIFT))
            dropped = queue.pushes[:len(queue.pushes) - (QUEUE_DEPTH - 1)]
            queue.pushes = queue.pushes[len(dropped):]
            queue.unknown_tokens |= any(dropped)
            if queue.unknown_tokens:
                queue.pushes = [False] * len(queue.pushes)
        control = channel_control(tile, direction, channel)
        token = task.configure.token
        if task.runs > MAX_REPEAT + 1:
            raise NotImplementedError(f"a task that runs {task.runs} times")
        if token:
            if tile not in self.controllers:
                raise ValueError(f"tile {tile} of {self.device.name} has no route for its task-complete tokens")
            self.out.append(Mask(control, self.controllers[tile] << 8, CONTROLLER_MASK))
        push = task.ids[0] | token << 31
        if op.repeat_param is not None:
            if task.runs != task.configure.repeat + 1:
                raise NotImplementedError(f"task {op.id}: a repeat count from a parameter with another walk")
            self.out.append(Update(control + 4, self.index(op.repeat_param), UPDATE_INCR, push))
        else:
            self.out.append(Write(control + 4, push | (task.runs - 1) << 16))
        queue.pushes.append(token and not queue.unknown_tokens)
        queue.tasks.append(task)
        task.started += 1

    def await_(self, op: M.Await, position: int) -> None:
        task = self.tasks[op.id]
        if not task.configure.token:
            raise ValueError(f"await of task {op.id}, which issues no token")
        self.sync(*task.channel)
        queue = self.state.of(task.channel)
        # the token proves the oldest token push and all pushes before it done
        if not queue.unknown_tokens and True in queue.pushes:
            del queue.pushes[:queue.pushes.index(True) + 1]
        first = next((i for i, t in enumerate(queue.tasks) if t.configure.token), None)
        if first is not None:
            for done in queue.tasks[:first + 1]:
                done.started -= 1
            del queue.tasks[:first + 1]
        self.pending[task] = None
        for waiting in list(self.pending):  # (an earlier await's task may be proven only now)
            if waiting.started == 0 and waiting.last_start < position:
                if not waiting.released:
                    self.release(waiting)
                del self.pending[waiting]

    def release(self, task: _Task) -> None:
        self.used[task.end.tile].difference_update(task.ids)
        task.released = True


def _absolute(op: M.Write32 | M.MaskWrite32 | M.MaskPoll) -> int:
    if op.column is None or op.row is None:
        if op.column is not op.row:
            raise ValueError(f"{type(op).__name__} with only one of column and row")
        return op.address
    return op.address | address(op.column, op.row, 0)


def sequence_ops(device: M.Device, sequence: M.Sequence, params: Sequence[M.Param], *,
                 args: Sequence[tuple[int, int]] | None = None, state: QueueState | None = None) -> list[Op]:
    """The operations of ``sequence`` of ``device`` (``params``: the module's).

    ``args``: per argument of the sequence the (argument index, byte offset) it is inside the caller's arguments
    (None: the sequence on its own). ``state``: the queue proof state shared with the sequences that run before in the
    same program (None: empty queues).
    """
    return _Lowering(device, sequence, params=params, args=args, state=state if state is not None else QueueState()).run()


def pdi_ids(module: M.Module) -> dict[str, int]:
    """The ids of the devices' PDIs in a fused program that loads them (``model.Main.expand`` False)."""
    return {d.name: i + 1 for i, d in enumerate(module.devices)}


def main_program(module: M.Module, configurations: Callable[[str], list[Op]]) -> list[Op]:
    """The control program of a fused design (``module.main``). ``configurations(device name)``: the operations that
    configure the device's array after its reset."""
    main = module.main
    if main is None:
        raise ValueError("a design without a main program")
    devices, ids = {d.name: d for d in module.devices}, pdi_ids(module)
    sequences = {(d.name, s.name): s for d in module.devices for s in d.sequences}
    state = QueueState()
    body: list[Op] = []
    scratchpads: set[int] = set()
    loads, configured = 0, None
    for entry in main.entries:
        if main.library or entry.device != configured:
            configured = entry.device
            if main.expand:
                body += [LoadPdi(2 - loads % 2), *configurations(entry.device)]
            else:
                body.append(LoadPdi(ids[entry.device]))
            loads += 1
        sequence = sequences[entry.device, entry.sequence]
        for op in sequence_ops(devices[entry.device], sequence, module.params, args=entry.args, state=state):
            if isinstance(op, Scratchpad):
                scratchpads.add(op.nbytes)
            else:
                body.append(op)
    if main.expand and loads % 2:
        body.append(LoadPdi(1))
    if len(scratchpads) > 1:
        raise NotImplementedError(f"sequences with scratchpads of different sizes: {sorted(scratchpads)}")
    return [*(Scratchpad(size) for size in scratchpads), *body]

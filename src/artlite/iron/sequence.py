"""The runtime sequence of a design: its function runs once and records shim tasks, task groups, register writes and the
parameters' synchronization as the model's statements."""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Generator
from dataclasses import dataclass, replace

from ..array import model as M
from .resources import Buffer, Lock, ScratchpadParameter
from .taplib import TensorAccessPattern, shim_dims


@dataclass(eq=False)
class RuntimeData:
    """An argument of the runtime sequence: a host buffer."""

    index: int
    type: M.MemType

    @property
    def shape(self) -> tuple[int, ...]:
        return self.type.shape


class ActiveSequence:
    """The sequence being recorded."""

    def __init__(self) -> None:
        self.body: list[M.Op] = []
        self.tasks = 0
        self.default: TaskGroup | None = None  # of the tasks that name no group: finished at the sequence's end
        self.open: set[TaskGroup] = set()
        self.synced = False
        self.parameters: dict[str, ScratchpadParameter] = {}  # (those the sequence names)
        self.buffers: dict[Buffer, None] = {}  # (those its tasks read or write)
        self.locks: dict[Lock, None] = {}  # (those its tasks take or give)

    def emit(self, stmt: M.Op) -> None:
        self.body.append(stmt)

    def parameter(self, param: ScratchpadParameter | None) -> str | None:
        if param is None:
            return None
        self.parameters.setdefault(param.name, param)
        return param.name

    def configure(self, end: str, bds: list[M.SeqBd], *, wait: bool, repeat: int = 0) -> int:
        """A task of ``end``'s DMA channel: ``bds`` one after the other, run ``repeat`` more times; its id."""
        cid = self.tasks
        self.tasks += 1
        chained = [replace(bd, next=i + 1) for i, bd in enumerate(bds[:-1])]
        self.emit(M.Configure(cid, end, [*chained, bds[-1]], wait, repeat))
        return cid

    def shim_bd(self, data: RuntimeData, tap: TensorAccessPattern, *, offset_parameter: ScratchpadParameter | None = None,
                length_parameter: ScratchpadParameter | None = None, length_unit: int | None = None,
                packet: int | None = None) -> M.SeqBd:
        """The BD that reads or writes ``tap`` of ``data``, from ``offset_parameter``'s value (elements) past the tap's
        offset. ``length_parameter``: its length is the parameter's value times ``length_unit`` elements (default: a
        run of the tap). ``packet``: the stream id of what it sends, where the FIFO's own does not say."""
        offset, sizes, strides = shim_dims(tap)
        run = math.prod(sizes[-3:])
        if length_parameter is None:
            return M.SeqBd(data.index, None, data.type, offset, run, sizes, strides, self.parameter(offset_parameter),
                           packet=None if packet is None else (0, packet))
        return M.SeqBd(data.index, None, data.type, offset, 0, sizes, strides, self.parameter(offset_parameter),
                       self.parameter(length_parameter), length_unit or run, None if packet is None else (0, packet))

    def shim_task(self, end: str, bds: list[M.SeqBd], *, wait: bool, repeat: int, group: TaskGroup | None,
                  repeat_parameter: ScratchpadParameter | None = None) -> None:
        """A started task of a shim end: ``group`` frees it when it finishes (``wait``: awaits it first).
        ``repeat_parameter``: its value + 1 are the task's runs, at most ``repeat`` + 1."""
        cid = self.configure(end, bds, wait=wait, repeat=repeat)
        self.emit(M.Start(cid, self.parameter(repeat_parameter)))
        if group is None:
            group = self.default = self.default or TaskGroup()
        (group.awaited if wait else group.others).append(cid)

    def transfer(self, end: str, data: RuntimeData, tap: TensorAccessPattern | None, *, wait: bool = False,
                 group: TaskGroup | None = None, offset_parameter: ScratchpadParameter | None = None,
                 length_parameter: ScratchpadParameter | None = None, length_unit: int | None = None,
                 repeat_parameter: ScratchpadParameter | None = None, packet: int | None = None) -> None:
        """One task of one BD (``shim_bd``) that ``tap``'s outermost of four dimensions repeats."""
        bd = self.shim_bd(data, tap or TensorAccessPattern.full(data.shape), offset_parameter=offset_parameter,
                          length_parameter=length_parameter, length_unit=length_unit, packet=packet)
        self.shim_task(end, [bd], wait=wait, repeat=math.prod((bd.sizes or [])[:-3]) - 1, group=group,
                       repeat_parameter=repeat_parameter)

    def finish(self) -> None:
        if self.default is not None:
            self.default.finish()
        if self.open:
            raise ValueError(f"{len(self.open)} task groups were not finished")


class TaskGroup:
    """Shim tasks that end together: ``finish`` waits for the awaited ones, then frees the BDs of all."""

    def __init__(self) -> None:
        self.awaited: list[int] = []
        self.others: list[int] = []
        active_sequence().open.add(self)

    def finish(self) -> None:
        seq = active_sequence()
        seq.open.discard(self)
        for cid in self.awaited:
            seq.emit(M.Await(cid))
        for cid in (*self.awaited, *self.others):
            seq.emit(M.Free(cid))
        self.awaited, self.others = [], []


def sync_parameters() -> None:
    """The parameters written by the host reach the cores here (once per sequence)."""
    seq = active_sequence()
    if not seq.synced:
        seq.synced = True
        seq.emit(M.SyncParams())


_sequence: contextvars.ContextVar[ActiveSequence | None] = contextvars.ContextVar("sequence", default=None)


def active_sequence() -> ActiveSequence:
    if (seq := _sequence.get()) is None:
        raise RuntimeError("outside a runtime sequence")
    return seq


@contextlib.contextmanager
def recording(seq: ActiveSequence) -> Generator[ActiveSequence]:
    token = _sequence.set(seq)
    try:
        yield seq
        seq.finish()
    finally:
        _sequence.reset(token)

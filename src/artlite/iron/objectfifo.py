"""Object FIFOs, their handles and links: descriptions, which ``split`` lowers.

A FIFO has one producer handle and a handle per consumer; a handle's ``endpoint`` holds it: a core (``Worker``), a link
or the runtime (``RuntimeEnd``). ``split``, ``join`` and ``forward`` make the FIFOs behind a memory tile and the link that
joins them there.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, overload

from ..array import model as M
from .device import Tile
from .flow import Bd, FlowEnd, Task
from .recorder import Val, core
from .resources import ScratchpadParameter
from .sequence import RuntimeData, TaskGroup, active_sequence
from .taplib import TensorAccessPattern


class Endpoint(Protocol):
    @property
    def tile(self) -> Tile: ...


@dataclass(frozen=True)
class RuntimeEnd:
    """The runtime as a FIFO's end: a shim tile (fills, drains) or a memory tile (tasks on buffers of the design's own)."""

    tile: Tile

    def __post_init__(self) -> None:
        if self.tile.row > 1:
            raise ValueError(f"the runtime's end of a FIFO on a core's tile {self.tile}")


class ObjectFifo:
    """A FIFO of ``depth`` objects of ``obj_type``. ``to_stream``: the order in which the producer's DMA reads an object,
    ``from_stream_per_cons``: in which every consumer's writes it (``design.stream_walk``); ``repeat_count``: how often
    the producer's memory tile sends each object; ``packet``: packet-switched, under this stream id."""

    def __init__(self, obj_type: M.MemType, *, name: str, depth: int = 2, to_stream: TensorAccessPattern | None = None,
                 from_stream_per_cons: TensorAccessPattern | None = None, repeat_count: int | None = None,
                 packet: int | None = None) -> None:
        if depth < 1:
            raise ValueError(f"{name}: depth {depth}")
        self.obj_type = obj_type
        self.name = name
        self.depth = depth
        self.to_stream = to_stream
        self.from_stream_per_cons = from_stream_per_cons
        self.repeat_count = repeat_count
        self.packet = packet
        self.producer: ObjectFifoHandle | None = None
        self.consumers: list[ObjectFifoHandle] = []

    def prod(self, depth: int | None = None, *, tile: Tile | None = None, channel: int | None = None) -> ObjectFifoHandle:
        """The producer's handle (``depth`` objects in its memory; the runtime's: on ``tile``), on DMA ``channel`` (None:
        any)."""
        if self.producer is None:
            self.producer = ObjectFifoHandle(self, depth=depth or self.depth, tile=tile, channel=channel)
        elif (tile is not None and self.producer.runtime_tile != tile) or \
                (channel is not None and self.producer.channel != channel):
            raise ValueError(f"{self.name}: the producer's handle is on another tile or channel")
        return self.producer

    def cons(self, depth: int | None = None, *, from_stream: TensorAccessPattern | None = None,
             tile: Tile | None = None, channel: int | None = None) -> ObjectFifoHandle:
        """A new consumer's handle (``depth`` objects in its memory; the rest: ``prod``)."""
        handle = ObjectFifoHandle(self, depth=depth or self.depth, tile=tile, channel=channel, consumer=True,
                                  walk=from_stream or self.from_stream_per_cons)
        self.consumers.append(handle)
        return handle

    def handles(self) -> list[ObjectFifoHandle]:
        return ([] if self.producer is None else [self.producer]) + self.consumers


class ObjectFifoHandle:
    """One end of a FIFO."""

    def __init__(self, fifo: ObjectFifo, *, depth: int, tile: Tile | None, channel: int | None, consumer: bool = False,
                 walk: TensorAccessPattern | None = None) -> None:
        self.fifo = fifo
        self.is_prod = not consumer
        self.depth = depth
        self.runtime_tile = tile  # (where the runtime holds it)
        self.channel = channel
        self.from_stream = walk
        self._endpoint: Endpoint | None = None

    @property
    def endpoint(self) -> Endpoint | None:
        return self._endpoint

    @endpoint.setter
    def endpoint(self, endpoint: Endpoint) -> None:
        if self._endpoint is not None and self._endpoint != endpoint:
            raise ValueError(f"{self.name}: the handle has an endpoint already")
        self._endpoint = endpoint

    @property
    def tile(self) -> tuple[int, int]:
        if self._endpoint is None:
            raise ValueError(f"{self.name}: a handle that no worker, link or runtime argument holds")
        return self._endpoint.tile.xy

    @property
    def name(self) -> str:
        return self.fifo.name

    @property
    def obj_type(self) -> M.MemType:
        return self.fifo.obj_type

    @property
    def end(self) -> str:
        """The name of this end in the model: __prod, __cons, or __cons<i> of several consumers."""
        if self.is_prod:
            return f"{self.name}__prod"
        consumers = self.fifo.consumers
        return f"{self.name}__cons" if len(consumers) == 1 else f"{self.name}__cons{consumers.index(self)}"

    @property
    def dma(self) -> str:
        """The name of this end's DMA in the model."""
        return f"{self.end}__dma"

    # --- in a core's function

    @overload
    def acquire(self, n: Literal[1]) -> Val: ...

    @overload
    def acquire(self, n: int) -> list[Val]: ...

    def acquire(self, n: int) -> Val | list[Val]:
        """Wait until the core holds ``n`` objects (those it holds already are the first of them)."""
        if not 1 <= n <= self.depth:
            raise ValueError(f"{self.name}: acquire of {n} objects, depth {self.depth}")
        rec = core()
        objects = [rec.value() for _ in range(n)]
        rec.emit(M.Acquire(self.end, [x.ref for x in objects]))
        rec.held[self] = max(rec.held[self], n)
        return objects[0] if n == 1 else objects

    def release(self, n: int) -> None:
        if not 1 <= n <= self.depth:
            raise ValueError(f"{self.name}: release of {n} objects, depth {self.depth}")
        rec = core()
        rec.emit(M.Release(self.end, n))
        rec.held[self] += 0

    # --- in the runtime sequence

    def fill(self, source: RuntimeData, tap: TensorAccessPattern | None = None, *, wait: bool = False,
             group: TaskGroup | None = None, offset_parameter: ScratchpadParameter | None = None,
             length_parameter: ScratchpadParameter | None = None, length_unit: int | None = None,
             repeat_parameter: ScratchpadParameter | None = None, packet: int | None = None) -> None:
        """Send ``tap`` of ``source`` (all of it by default) into the FIFO as one task (``sequence.transfer``)."""
        if not self.is_prod:
            raise ValueError(f"{self.name}: fill() needs a producer's handle")
        active_sequence().transfer(self.dma, source, tap, wait=wait, group=group, offset_parameter=offset_parameter,
                                   length_parameter=length_parameter, length_unit=length_unit,
                                   repeat_parameter=repeat_parameter, packet=packet)

    def drain(self, dest: RuntimeData, tap: TensorAccessPattern | None = None, *, wait: bool = False,
              group: TaskGroup | None = None, offset_parameter: ScratchpadParameter | None = None,
              length_parameter: ScratchpadParameter | None = None, length_unit: int | None = None,
              repeat_parameter: ScratchpadParameter | None = None) -> None:
        """Write what comes out of the FIFO to ``tap`` of ``dest``, as ``fill``."""
        if self.is_prod:
            raise ValueError(f"{self.name}: drain() needs a consumer's handle")
        active_sequence().transfer(self.dma, dest, tap, wait=wait, group=group, offset_parameter=offset_parameter,
                                   length_parameter=length_parameter, length_unit=length_unit,
                                   repeat_parameter=repeat_parameter)

    def task(self, *bds: Bd, runs: int = 1, wait: bool = False) -> Task:
        """A task of the runtime's end on a memory tile (``flow.FlowEnd.task``)."""
        assert self.runtime_tile is not None, self.name
        return FlowEnd(self.dma, self.runtime_tile, self.channel).task(*bds, runs=runs, wait=wait)

    # --- the FIFOs behind a memory tile

    def forward(self, *, tile: Tile, name: str, obj_type: M.MemType | None = None, depth: int | None = None,
                to_stream: TensorAccessPattern | None = None, repeat_count: int | None = None) -> ObjectFifo:
        """The FIFO that passes this one's objects on from the memory ``tile`` (in objects of ``obj_type``)."""
        return self.split([0], tile=tile, names=[name], obj_types=[obj_type or self.obj_type],
                          depths=[depth or self.depth], to_stream=[to_stream], repeat_counts=[repeat_count])[0]

    def split(self, offsets: Sequence[int], *, tile: Tile, names: Sequence[str],
              obj_types: Sequence[M.MemType] | None = None, depths: Sequence[int] | None = None,
              to_stream: Sequence[TensorAccessPattern | None] | None = None,
              repeat_counts: Sequence[int | None] | None = None) -> list[ObjectFifo]:
        """The FIFOs that each pass on the part of this one's objects from their offset."""
        if self.is_prod:
            raise ValueError(f"{self.name}: split() needs a consumer's handle")
        n = len(offsets)
        fifos = [ObjectFifo(t, name=name, depth=d, to_stream=walk, repeat_count=r) for name, t, d, walk, r in zip(
            names, obj_types or [self.obj_type] * n, depths or [self.depth] * n, to_stream or [None] * n,
            repeat_counts or [None] * n, strict=True)]
        ObjectFifoLink(self, [f.prod() for f in fifos], tile, dst_offsets=offsets)
        return fifos

    def join(self, offsets: Sequence[int], *, tile: Tile, names: Sequence[str],
             obj_types: Sequence[M.MemType] | None = None, depths: Sequence[int] | None = None,
             from_stream: Sequence[TensorAccessPattern | None] | None = None) -> list[ObjectFifo]:
        """The FIFOs whose objects are this one's parts from their offsets."""
        if not self.is_prod:
            raise ValueError(f"{self.name}: join() needs a producer's handle")
        n = len(offsets)
        fifos = [ObjectFifo(t, name=name, depth=d, from_stream_per_cons=walk) for name, t, d, walk in zip(
            names, obj_types or [self.obj_type] * n, depths or [self.depth] * n, from_stream or [None] * n, strict=True)]
        ObjectFifoLink([f.cons() for f in fifos], self, tile, src_offsets=offsets)
        return fifos


class ObjectFifoLink:
    """FIFOs joined in a memory tile: several sources into one destination (at ``src_offsets`` of its object), or one
    source into several destinations (from ``dst_offsets`` of its object)."""

    def __init__(self, srcs: list[ObjectFifoHandle] | ObjectFifoHandle, dsts: list[ObjectFifoHandle] | ObjectFifoHandle,
                 tile: Tile, *, src_offsets: Sequence[int] = (), dst_offsets: Sequence[int] = ()) -> None:
        self.srcs = srcs if isinstance(srcs, list) else [srcs]
        self.dsts = dsts if isinstance(dsts, list) else [dsts]
        self.src_offsets, self.dst_offsets = list(src_offsets), list(dst_offsets)
        if not self.srcs or not self.dsts or min(len(self.srcs), len(self.dsts)) != 1:
            raise ValueError("a link joins one end to one or several")
        self.tile = tile
        for handle in (*self.srcs, *self.dsts):
            handle.endpoint = self

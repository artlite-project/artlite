"""Streams and DMA programs a design writes itself, without a FIFO: flows between tiles, the BD chains of a tile's DMA
channels and the tasks the runtime sequence gives a memory tile's channel."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..array import model as M
from .device import Tile
from .resources import Buffer, Lock
from .sequence import ActiveSequence, RuntimeData, TaskGroup, active_sequence
from .taplib import TensorAccessPattern


@dataclass(frozen=True)
class Bd:
    """A BD of a core's or a memory tile's DMA: ``tap`` of ``buffer`` (all of it by default), after it took ``acquire``,
    before it gives ``release`` (one each). ``bd_id``: the descriptor's number (None: any). ``iteration``: (count, stride):
    in run i of its task it starts i % count strides further."""

    buffer: Buffer
    tap: TensorAccessPattern | None = None
    acquire: Lock | None = None
    release: Lock | None = None
    bd_id: int | None = None
    iteration: tuple[int, int] | None = None

    def walk(self) -> tuple[int, int, list[tuple[int, int]] | None]:
        """(offset, length, the walk where it is not a plain run)."""
        if self.tap is None:
            return 0, self.buffer.type.elements, None
        if self.tap.padding is not None:
            raise NotImplementedError(f"a BD of {self.buffer.name} with a padded pattern")
        walk = list(zip(self.tap.sizes, self.tap.strides))
        plain = len(walk) == 1 and walk[0][1] == 1
        return self.tap.offset, math.prod(self.tap.sizes), None if plain else walk

    def locks(self) -> tuple[tuple[str, int, bool] | None, tuple[str, int] | None]:
        return (None if self.acquire is None else (self.acquire.name, 1, True),
                None if self.release is None else (self.release.name, 1))


class Task:
    """A task of a memory tile's channel in the runtime sequence."""

    def __init__(self, seq: ActiveSequence, cid: int) -> None:
        self._seq, self._id = seq, cid

    def start(self) -> None:
        self._seq.emit(M.Start(self._id))

    def await_(self) -> None:
        self._seq.emit(M.Await(self._id))

    def free(self) -> None:
        self._seq.emit(M.Free(self._id))


@dataclass(frozen=True)
class FlowEnd:
    """One end of a flow: the DMA channel ``channel`` (None: any) of ``tile``."""

    name: str
    tile: Tile
    channel: int | None

    def task(self, *bds: Bd, runs: int = 1, wait: bool = False) -> Task:
        """A task of ``bds`` in turn, ``runs`` times, on this memory tile's channel: to be started, awaited (with ``wait``)
        and freed."""
        seq = active_sequence()
        chain = []
        for bd in bds:
            seq.buffers[bd.buffer] = None
            seq.locks |= {k: None for k in (bd.acquire, bd.release) if k is not None}
            offset, length, walk = bd.walk()
            acquire, release = bd.locks()
            chain.append(M.SeqBd(None, bd.buffer.name, bd.buffer.type, offset, length,
                                 None if walk is None else [n for n, _ in walk],
                                 None if walk is None else [t for _, t in walk], acquire=acquire, release=release,
                                 iteration=None if bd.iteration is None else (*bd.iteration, 0)))
        return Task(seq, seq.configure(self.name, chain, wait=wait, repeat=runs - 1))


class Flow:
    """A stream from ``src``'s DMA to ``dst``'s (or to several tiles'). A shim end's transfers: ``fill``, ``drain``."""

    def __init__(self, src: Tile, dst: Tile | Sequence[Tile], *, name: str, src_channel: int | None = None,
                 dst_channel: int | None = None) -> None:
        self.source = FlowEnd(f"{name}_src", src, src_channel)
        self.dests = [FlowEnd(f"{name}_dst", dst, dst_channel)] if isinstance(dst, Tile) else [
            FlowEnd(f"{name}_dst{i}", tile, dst_channel) for i, tile in enumerate(dst)]

    def ends(self) -> list[FlowEnd]:
        return [self.source, *self.dests]

    def endpoint(self, tile: Tile) -> FlowEnd:
        (end,) = [e for e in self.ends() if e.tile == tile]
        return end

    def fill(self, source: RuntimeData, tap: TensorAccessPattern | None = None, *, wait: bool = False,
             group: TaskGroup | None = None) -> None:
        active_sequence().transfer(self.source.name, source, tap, wait=wait, group=group)

    def drain(self, dest: RuntimeData, tap: TensorAccessPattern | None = None, *, wait: bool = False,
              group: TaskGroup | None = None) -> None:
        (end,) = self.dests
        active_sequence().transfer(end.name, dest, tap, wait=wait, group=group)

    def lower(self, device: M.Device) -> None:
        device.route_ends += [M.RouteEnd(e.name, e.tile.xy, e.channel) for e in self.ends()]
        device.routes.append(M.Route(self.source.name, [e.name for e in self.dests]))


@dataclass(frozen=True)
class DmaChannel:
    """A channel's program: ``bds`` in turn, for ever. ``channel``: a flow's end, or the number of a channel whose stream
    is a ``PacketFlow``."""

    direction: str  # (S2MM, MM2S)
    channel: FlowEnd | int
    bds: list[Bd]


@dataclass(frozen=True)
class TileDma:
    """The programs of channels of ``tile``'s DMA."""

    tile: Tile
    channels: list[DmaChannel]

    def bds(self) -> list[Bd]:
        return [bd for ch in self.channels for bd in ch.bds]

    def lower(self, device: M.Device) -> None:
        for ch in self.channels:
            chain = []
            for i, bd in enumerate(ch.bds):
                offset, length, walk = bd.walk()
                acquire, release = bd.locks()
                chain.append(M.Bd(bd.buffer.name, offset, length, walk, None, acquire, release, (i + 1) % len(ch.bds),
                                  iteration=None if bd.iteration is None else (*bd.iteration, 0), id=bd.bd_id))
            device.chains.append(M.Chain(self.tile.xy, ch.direction,
                                         ch.channel if isinstance(ch.channel, int) else ch.channel.name, chain))

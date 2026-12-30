"""The split of a design's FIFOs into pools (the objects of one end in one tile's memory), the pools' core and DMA ends,
and the routes between the ends.

A FIFO whose two ends reach one memory (a core and its neighbour) is one pool that both cores use. Every other FIFO has a
pool per end that is not the runtime's, a DMA end each, and a route between them. A link's FIFOs share one pool in its
memory tile, whose object is the whole one (a join's output, a split's input, a forward's larger side) and whose segments
are the other FIFOs' parts.

Depth of an end's pool: its handle's where the FIFO's handles have different depths. Else one object more than its core
holds at a time (the next one comes in meanwhile), of the FIFO's ``depth``; all of ``depth`` where the core takes none,
one where ``depth`` is.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..array import model as M
from .objectfifo import ObjectFifo, ObjectFifoHandle, ObjectFifoLink, RuntimeEnd

MEM = 1  # (row)


def _reaches(a: M.Tile, b: M.Tile) -> bool:
    """Whether the core at ``a`` accesses the memory of the core tile ``b``."""
    (ac, ar), (bc, br) = a, b
    return ar > MEM and br > MEM and ((br == ar and bc in (ac, ac - 1)) or (bc == ac and abs(br - ar) == 1))


def _shared_tile(fifo: ObjectFifo, prod: ObjectFifoHandle) -> M.Tile | None:
    """The tile whose memory holds the objects of both ends, if one can: two cores next to each other, and no DMA is
    needed for a walk, a repeat, several consumers or a packet header."""
    if len(fifo.consumers) > 1 or fifo.packet is not None or fifo.repeat_count is not None or fifo.to_stream is not None:
        return None
    (cons,) = fifo.consumers
    if cons.from_stream is not None:
        return None
    return prod.tile if _reaches(cons.tile, prod.tile) else cons.tile if _reaches(prod.tile, cons.tile) else None


class Split:
    """``held``: the most objects a core holds at a time, per handle its function uses."""

    def __init__(self, device: M.Device, held: dict[ObjectFifoHandle, int]) -> None:
        self.device = device
        self.held = held
        self.linked: dict[ObjectFifoHandle, tuple[M.Pool, list[str]]] = {}  # -> (its link's pool, its segments there)

    def _depth(self, handle: ObjectFifoHandle) -> int:
        fifo = handle.fifo
        assert fifo.producer is not None
        size = fifo.producer.depth
        if any(h.depth != size for h in fifo.consumers):
            return handle.depth
        held = self.held.get(handle, 0)
        return size if held == 0 or size == 1 else held + 1

    def link(self, link: ObjectFifoLink) -> None:
        srcs, dsts = link.srcs, link.dsts
        if len(srcs) > 1:
            owner, offsets = dsts[0], link.src_offsets
        elif len(dsts) > 1:
            owner, offsets = srcs[0], link.dst_offsets
        else:
            (src,), (dst,), offsets = srcs, dsts, [0]
            walk = dst.fifo.to_stream
            larger = dst.obj_type.elements > src.obj_type.elements and (walk is None or walk.padding is None)
            owner = dst if larger else src
        whole = owner.obj_type.elements
        parts = [M.Segment(f"s{i}", at, end - at) for i, (at, end) in enumerate(zip(offsets, [*offsets[1:], whole]))]
        if offsets[0] != 0 or len(offsets) != max(len(srcs), len(dsts)) or any(s.size <= 0 for s in parts):
            raise ValueError(f"{owner.name}: offsets {offsets} do not split the object in order")
        if len({h.fifo.repeat_count for h in dsts}) > 1:
            raise ValueError(f"{owner.name}: the parts of one object with different repeat counts")
        pool = M.Pool(f"{owner.end}__pool", link.tile.xy, owner.obj_type,
                      owner.depth if owner.is_prod else self._depth(owner), owner.name, parts,
                      repeat=dsts[0].fifo.repeat_count)
        self.device.pools.append(pool)
        for handles in (srcs, dsts):
            for i, handle in enumerate(handles):
                self.linked[handle] = pool, [f"s{i}"] if len(handles) > 1 else [s.name for s in parts]

    def fifo(self, fifo: ObjectFifo) -> None:
        prod = fifo.producer
        assert prod is not None
        ends = (prod, *fifo.consumers)
        if not any(h in self.linked for h in ends) and (tile := _shared_tile(fifo, prod)):
            pool = M.Pool(f"{fifo.name}__pool", tile, fifo.obj_type, max(h.depth for h in ends), fifo.name,
                          [M.Segment("s0", 0, fifo.obj_type.elements)])
            self.device.pools.append(pool)
            for handle in ends:
                self._core_end(handle, pool)
            return
        for handle in ends:
            self._dma(handle)
        self.device.routes.append(M.Route(prod.dma, [h.dma for h in fifo.consumers], fifo.packet))

    def _core_end(self, handle: ObjectFifoHandle, pool: M.Pool) -> None:
        if handle in self.held:
            self.device.core_ends.append(M.CoreEnd(handle.end, handle.tile, "fill" if handle.is_prod else "drain", pool.name))

    def _dma(self, handle: ObjectFifoHandle) -> None:
        """The DMA behind an end: a pool's, or one the runtime has tasks for."""
        fifo, tile = handle.fifo, handle.tile
        walk = fifo.to_stream if handle.is_prod else handle.from_stream
        if isinstance(handle.endpoint, RuntimeEnd):
            if walk is not None:
                raise ValueError(f"{fifo.name}: a walk of the runtime's end (its tasks have one each)")
            self.device.route_ends.append(M.RouteEnd(handle.dma, tile, handle.channel))
            return
        if handle in self.linked:
            pool, segments = self.linked[handle]
        else:
            pool, segments = M.Pool(f"{handle.end}__pool", tile, fifo.obj_type, self._depth(handle), fifo.name,
                                    [M.Segment("s0", 0, fifo.obj_type.elements)],
                                    repeat=fifo.repeat_count if handle.is_prod else None), ["s0"]
            self.device.pools.append(pool)
            self._core_end(handle, pool)
        walks = pads = None
        if walk is not None:
            if walk.offset or sum((n - 1) * t for n, t in zip(walk.sizes, walk.strides)) >= pool.type.elements:
                raise ValueError(f"{fifo.name}: {walk} leaves an object of {pool.type}")
            walks = [list(zip(walk.sizes, walk.strides)) for _ in segments]
            pads = None if walk.padding is None else [list(walk.padding) for _ in segments]
        self.device.dma_ends.append(M.DmaEnd(handle.dma, tile, "drain" if handle.is_prod else "fill", pool.name, fifo.name,
                                             segments if len(pool.segments) > 1 else None, walks, pads, handle.channel))


def reached(handles: Iterable[ObjectFifoHandle]) -> tuple[list[ObjectFifo], list[ObjectFifoLink]]:
    """The FIFOs of ``handles`` and those that links connect them to (in the order they are reached), and the links."""
    fifos: dict[ObjectFifo, None] = {}
    links: dict[ObjectFifoLink, None] = {}

    def visit(fifo: ObjectFifo) -> None:
        if fifo in fifos:
            return
        fifos[fifo] = None
        if fifo.producer is None or not fifo.consumers:
            raise ValueError(f"FIFO {fifo.name} needs a producer and a consumer")
        for handle in fifo.handles():
            if isinstance(link := handle.endpoint, ObjectFifoLink):
                links[link] = None
                for other in (*link.srcs, *link.dsts):
                    visit(other.fifo)

    for handle in handles:
        visit(handle.fifo)
    return list(fifos), list(links)

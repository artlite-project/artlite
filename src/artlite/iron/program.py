"""``Program``: a design's workers and runtime as one device of the model, at its split stage."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from ..array import model as M
from . import recorder
from .controlflow import forever_, range_
from .flow import Flow
from .objectfifo import ObjectFifoHandle
from .resources import Buffer, Kernel, ScratchpadParameter
from .runtime import Runtime
from .split import Split, reached
from .worker import Worker


class Program:
    def __init__(self, rt: Runtime, workers: Sequence[Worker] = (), *, shared_receivers: bool = False,
                 compact: bool = False) -> None:
        """``shared_receivers``: ``model.Device.shared_receivers``; ``compact``: ``model.Core.compact`` of every core."""
        self.runtime = rt
        self.workers = list(workers)
        self.shared_receivers, self.compact = shared_receivers, compact

    def resolve_program(self) -> M.Module:
        rt, workers = self.runtime, self.workers
        device = M.Device("main", shared_receivers=self.shared_receivers)
        held: dict[ObjectFifoHandle, int] = {}
        for worker in workers:
            with recorder.recording(recorder.Core()) as rec:
                for _ in forever_() if worker.while_true else range_(1):
                    worker.core_fn(*worker.fn_args)
            device.cores.append(M.Core(worker.tile.xy, rec.body, worker.stack_size, self.compact))
            held |= rec.held
        seq = rt.record()
        device.sequences = [M.Sequence("sequence", rt.types, seq.body)]

        args = list(dict.fromkeys(arg for worker in workers for arg in worker.args if isinstance(
            arg, ObjectFifoHandle | Buffer | Kernel | ScratchpadParameter)))
        for kernel in (a for a in args if isinstance(a, Kernel)):
            if device.functions.setdefault(kernel.name, kernel.arg_types) != kernel.arg_types:
                raise ValueError(f"kernel {kernel.name}: declared with two signatures")
        of_dmas = [bd for dma in rt.dmas for bd in dma.bds()]
        buffers = dict.fromkeys([*(a for a in args if isinstance(a, Buffer)), *(bd.buffer for bd in of_dmas),
                                 *seq.buffers])
        locks = dict.fromkeys([*rt.locks, *(k for bd in of_dmas for k in (bd.acquire, bd.release) if k is not None),
                               *seq.locks])
        device.buffers = [b.declaration() for b in buffers]
        device.locks = [k.declaration() for k in locks]
        _distinct("buffers", (b.name for b in device.buffers))
        _distinct("locks", (k.name for k in device.locks))

        fifos, links = reached([*rt.fifos, *(a for a in args if isinstance(a, ObjectFifoHandle))])
        _distinct("FIFOs", (f.name for f in fifos))
        split = Split(device, held)
        for link in links:
            split.link(link)
        for fifo in fifos:
            split.fifo(fifo)
        for lowered in (*rt.dmas, *rt.flows):
            lowered.lower(device)

        ends = (*device.dma_ends, *device.core_ends, *device.route_ends)
        tiles = {x.tile for x in (*device.cores, *device.buffers, *device.locks, *device.pools, *ends)}
        tiles |= {end.xy for f in rt.flows if not isinstance(f, Flow) for end in (f.src, f.dst)}
        device.tiles = sorted(tiles)
        params = {a.name: a for a in args if isinstance(a, ScratchpadParameter)} | seq.parameters
        return M.Module([device], [M.Param(p.name, p.dtype) for p in params.values()])


def _distinct(what: str, names: Iterable[str]) -> None:
    if twice := [name for name, n in Counter(names).items() if n > 1]:
        raise ValueError(f"two {what} of one name: {twice}")

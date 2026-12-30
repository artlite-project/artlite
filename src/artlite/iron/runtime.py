"""``Runtime``: the host's side of a design, a function of its argument buffers and FIFO handles that writes the runtime
sequence, and the streams, DMA programs and locks no worker's arguments name."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ..array import model as M
from .flow import Flow, TileDma
from .objectfifo import ObjectFifoHandle, RuntimeEnd
from .resources import Lock, PacketFlow
from .sequence import ActiveSequence, RuntimeData, recording
from .worker import flatten


class Runtime:
    """``fn_args``: array types (the sequence's arguments, in order), the FIFO handles the runtime holds and lists of them;
    every handle the function uses is among them."""

    def __init__(self, seq_fn: Callable[..., None], fn_args: Sequence[object]) -> None:
        self.seq_fn = seq_fn
        self.args: list[object] = []  # (what the function is called with)
        self.types: list[M.MemType] = []
        self.fifos: list[ObjectFifoHandle] = []
        self.flows: list[Flow | PacketFlow] = []
        self.dmas: list[TileDma] = []
        self.locks: list[Lock] = []
        for arg in fn_args:
            if isinstance(arg, M.MemType):
                self.args.append(RuntimeData(len(self.types), arg))
                self.types.append(arg)
                continue
            self.args.append(arg)
            for handle in flatten([arg]):
                if not isinstance(handle, ObjectFifoHandle) or handle.runtime_tile is None:
                    raise TypeError(f"an argument of the runtime sequence: {handle!r}")
                handle.endpoint = RuntimeEnd(handle.runtime_tile)
                self.fifos.append(handle)

    def add_flow(self, flow: Flow | PacketFlow) -> None:
        self.flows.append(flow)

    def add_tile_dma(self, dma: TileDma) -> None:
        self.dmas.append(dma)

    def add_lock(self, lock: Lock) -> None:
        self.locks.append(lock)

    def record(self) -> ActiveSequence:
        """The sequence's function run once."""
        with recording(ActiveSequence()) as seq:
            self.seq_fn(*self.args)
        return seq

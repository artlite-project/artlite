"""The named resources of a design besides its FIFOs: buffers, locks, kernels, parameters, packet flows."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..array import model as M
from .device import Tile
from .recorder import Val, core, let, operand
from .types import DType, array, scalar

if TYPE_CHECKING:
    from .worker import Worker


class Buffer:
    """A buffer in a tile's memory: a core's that takes it, or ``tile``'s. In a core's function ``buffer[i]`` reads an
    element (32 bits)."""

    def __init__(self, type: M.MemType | None = None, *, name: str, initial_value: np.ndarray | None = None,
                 tile: Tile | None = None, address: int | None = None, mem_bank: int | None = None) -> None:
        if type is None:
            if initial_value is None:
                raise ValueError(f"buffer {name}: neither a type nor an initial value")
            type = array(initial_value.shape, initial_value.dtype.type)
        self.type = type
        self.name = name
        self.initial_value = initial_value
        self.tile = tile
        self.address = address
        self.mem_bank = mem_bank
        self.owner: Worker | None = None  # the core that takes it, if only one may (no tile given)

    @property
    def ref(self) -> str:
        return "@" + self.name

    def __getitem__(self, index: int) -> Val:
        return let("load", self, index)

    def declaration(self) -> M.Buffer:
        if self.tile is None:
            raise ValueError(f"buffer {self.name}: no tile, and no worker takes it")
        init: int | list[int] | None = None
        if self.initial_value is not None:
            values = np.ascontiguousarray(self.initial_value).ravel()
            if values.nbytes != self.type.nbytes or values.dtype.kind not in "iu":
                raise ValueError(f"buffer {self.name}: {self.type}, initial values {values.dtype}[{values.size}]")
            values = values.view(f"i{values.itemsize}")
            init = int(values[0]) if (values == values[0]).all() else [int(v) for v in values.tolist()]
        return M.Buffer(self.name, self.tile.xy, self.type, self.address, self.mem_bank, init)


class Lock:
    """A lock of ``tile`` that DMA programs or kernels take and give (``lock_id``: its number, None: any)."""

    def __init__(self, tile: Tile, *, name: str, lock_id: int | None = None, init: int = 0) -> None:
        self.tile = tile
        self.name = name
        self.lock_id = lock_id
        self.init = init

    def declaration(self) -> M.Lock:
        return M.Lock(self.name, self.tile.xy, self.init, self.lock_id)


class Kernel:
    """A kernel of the design's source: called in a core's function, it records the call."""

    def __init__(self, name: str, arg_types: Sequence[M.MemType | DType]) -> None:
        self.name = name
        self.arg_types = [t if isinstance(t, M.MemType) else scalar(t) for t in arg_types]

    def __call__(self, *args: object) -> None:
        core().emit(M.Call(self.name, [operand(a) for a in args]))


class ScratchpadParameter:
    """A value the host writes before a run."""

    def __init__(self, name: str, dtype: DType) -> None:
        self.name = name
        self.dtype = scalar(dtype)

    def read(self) -> Val:
        rec = core()
        var = rec.value()
        rec.emit(M.ReadParam(var.ref, self.name))
        return var


@dataclass(frozen=True)
class PacketFlow:
    """A packet-switched stream between numbered ports (``model.PORTS``) of two tiles, under stream id ``pkt_id``."""

    pkt_id: int
    src: Tile
    dst: Tile
    src_port: str = "DMA"
    src_channel: int = 0
    dst_port: str = "DMA"
    dst_channel: int = 0
    keep_pkt_header: bool = False

    def lower(self, device: M.Device) -> None:
        device.packet_flows.append(M.PacketFlow(
            self.pkt_id, (self.src.xy, self.src_port, self.src_channel), [(self.dst.xy, self.dst_port, self.dst_channel)],
            self.keep_pkt_header))

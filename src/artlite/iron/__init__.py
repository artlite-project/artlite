"""The front end of the array designs: a design's FIFOs, workers and runtime sequence in Python, which a ``Program``
records as the model (``artlite.array.model``) that ``artlite.array.build`` compiles.

The objects are plain descriptions. ``Program.resolve_program`` runs each worker's function and the sequence's once:
every operation they make becomes a statement. The names are those of MLIR-AIE's IRON where the meaning is the same."""

from __future__ import annotations

from ..array.model import MM2S, S2MM
from .flow import Bd, DmaChannel, Flow, TileDma
from .objectfifo import ObjectFifo, ObjectFifoHandle, ObjectFifoLink
from .program import Program
from .resources import Buffer, Kernel, Lock, PacketFlow, ScratchpadParameter
from .runtime import Runtime
from .sequence import RuntimeData, TaskGroup, sync_parameters
from .worker import Worker

__all__ = ["MM2S", "S2MM", "Bd", "Buffer", "DmaChannel", "Flow", "Kernel", "Lock", "ObjectFifo", "ObjectFifoHandle",
           "ObjectFifoLink", "PacketFlow", "Program", "Runtime", "RuntimeData", "ScratchpadParameter", "TaskGroup",
           "TileDma", "Worker", "sync_parameters"]

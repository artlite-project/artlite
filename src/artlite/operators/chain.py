"""One shim task from a chain of BDs: the runtime sequence's ``chained_fill``.

A shim channel queues at most ``SHIM_QUEUE`` tasks and a BD iterates at most ``MAX_BD_ITER`` times, so the streams
that read several pieces per pass (a GEMM's weights per K chunk, an attention's Q, history and chunk) are written as one
task whose BDs, each iterating over the passes, are chained: the stream is [pass][BD][d2][d1][d0].
"""

from collections.abc import Sequence
from dataclasses import dataclass

from ..iron import ObjectFifoHandle, RuntimeData, ScratchpadParameter, TaskGroup
from ..iron.sequence import active_sequence
from ..iron.taplib import TensorAccessPattern
from .design import MAX_BD_ITER, TILE_BDS


@dataclass(frozen=True)
class ChainPart:
    """A BD of ``chained_fill`` reading another runtime buffer than the fill's, or with a scratchpad parameter: the
    element offset added to the tap's, or the transfer's length in passes of the tap (as ``ObjectFifoHandle.fill``),
    or in ``length_unit`` elements (a tap of one pass per unit: [1, 2, d1, d0] with length_unit d1 d0 keeps d2's stride,
    which a d2 of size 1 loses); packet: the stream id its transfer goes out under, where packet-switched FIFOs pin
    one channel together (a task of any of them may then move objects of the others)."""

    src: RuntimeData
    tap: TensorAccessPattern
    offset_parameter: ScratchpadParameter | None = None
    length_parameter: ScratchpadParameter | None = None
    length_unit: int | None = None
    packet: int | None = None


def chained_fill(end: ObjectFifoHandle, src: RuntimeData, taps: Sequence[TensorAccessPattern | ChainPart],
                 group: TaskGroup | None, *, wait: bool = False,
                 repeat_parameter: ScratchpadParameter | None = None) -> None:
    """A runtime-sequence fill (or drain: a consumer handle) of ``end`` (a shim ObjectFifoHandle) from ``src`` as ONE
    task whose BD chain reads ``taps`` in order, the task repeated taps[0].sizes[0] times: every tap is
    [repeat, d2, d1, d0] with the repeat as its BD's iteration (all taps the same repeat count), so
    the stream is [repeat][tap][d2][d1][d0]. A ``ChainPart`` reads its own buffer and parameters. Enrolled in
    ``group`` (freed when it finishes; ``wait``: awaited). ``repeat_parameter``: a ScratchpadParameter n, the task
    runs n + 1 times (at most taps[0].sizes[0])."""
    parts = [ChainPart(src, p) if isinstance(p, TensorAccessPattern) else p for p in taps]
    reps = parts[0].tap.sizes[0]
    assert all(len(p.tap.sizes) == 4 and p.tap.sizes[0] == reps for p in parts) and reps <= MAX_BD_ITER
    assert len(parts) <= TILE_BDS, f"a chain of {len(parts)} BDs: a shim tile's DMA has {TILE_BDS}"
    seq = active_sequence()
    bds = [seq.shim_bd(p.src, p.tap, offset_parameter=p.offset_parameter, length_parameter=p.length_parameter,
                       length_unit=p.length_unit, packet=p.packet) for p in parts]
    seq.shim_task(end.dma, bds, wait=wait, repeat=reps - 1, group=group, repeat_parameter=repeat_parameter)

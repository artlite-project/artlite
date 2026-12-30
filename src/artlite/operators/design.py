"""Building blocks of the operators' array designs (``artlite.iron``): the array's geometry, loops and access patterns."""

from collections.abc import Iterator, Sequence

from ..array import model as M
from ..iron.controlflow import range_
from ..iron.recorder import Val
from ..iron.resources import ScratchpadParameter
from ..iron.taplib import TensorAccessPattern
from ..txn import QUEUE_DEPTH, SHIM_BDS, HardwareLimitError

COLS = 8  # array columns
ROWS = 4  # compute rows per column (rows 2-5; memtile row 1, shim row 0)

# Shim DMA limits the designs' runtime sequences are written around (``txn`` checks the host-built transactions')
MAX_BD_ITER = 64  # a BD's iteration count (a task repeats its chain at most this often: longer runs are split)
SHIM_QUEUE = QUEUE_DEPTH  # tasks queued on a shim channel (more stall the controller before later fills: a hang)
TILE_BDS = SHIM_BDS  # BDs of a shim tile's DMA: a GEMM's weight fills, an A strip, the C drains of the chunks in flight
MAX_CHAIN_BDS = TILE_BDS - 2  # BDs of a chained weight fill (a policy bound, not the hardware's: the tile's BDs less
# the A strip's and one C drain's; ``Dataflow`` checks every column's chains against it)
MAX_BD_STEP_WORDS = 1 << 20  # a shim BD dimension's stride, in words (``txn.Txn.shim_bd``: the descriptor's step field)
MAX_INNER_WORDS = 1023  # a shim BD's innermost dimension, in words (its size field: ``txn``)


def check_bd_iterations(n: int, what: str) -> None:
    """HardwareLimitError where a BD of ``what`` would repeat ``n`` times, more than ``MAX_BD_ITER``."""
    if n > MAX_BD_ITER:
        raise HardwareLimitError(f"{what}: a BD repeats {n} times, at most {MAX_BD_ITER}")


def steps(n: int, t_p: ScratchpadParameter | None, unit: int) -> Iterator[Val]:
    """A core's loop over its share of a chunk in steps of ``unit`` tokens (a power of two): n steps, or with ``t_p``
    (a chunk size's: ``prefill.chunks.CHUNK_T``, ``SUB_T``) as many as its value holds."""
    return range_(n if t_p is None else t_p.read() // unit)


def ceildiv_i32(value: Val, d: int) -> Val:
    """ceil(value / d) of a non-negative i32 value up to 65536 and the positive constant d, in a core's program (a shift
    by d's power of two, then a multiply by a magic constant: exact up to 65536)."""
    assert d > 0, d
    if d == 1:
        return value
    g = d & -d
    q, odd = (value + (d - 1)) // g, d // g
    if odd == 1:
        return q
    shift = 16
    magic = -(-(1 << shift) // odd)
    q_max = (65536 + d - 1) // g
    assert q_max * magic < (1 << 31) and q_max * (magic * odd - (1 << shift)) < (1 << shift), d
    return q * magic >> shift


def linear_tap(size: int, offset: int, length: int) -> TensorAccessPattern:
    """``length`` consecutive elements from ``offset`` of a 1-D tensor of ``size`` elements."""
    return TensorAccessPattern((size,), offset, [1, 1, 1, length], [0, 0, 0, 1])


def stream_walk(n: int, dims: Sequence[tuple[int, int]],
                pad: Sequence[tuple[int, int]] | None = None) -> TensorAccessPattern:
    """An ObjectFifo walk (``to_stream`` / ``from_stream``) of each transfer of ``n`` elements: ``dims``
    are (size, stride) pairs, outermost first; ``pad`` (a memtile's MM2S only) gives (before, after)
    elements per dimension. A padded MM2S moves exactly its padded walk, an unpadded
    one the whole object: all-zero ``pad`` reads only the walk's part of the object."""
    tap = TensorAccessPattern((n,), 0, [s for s, _ in dims], [st for _, st in dims])
    if pad and not any(b or a for b, a in pad):  # (TensorAccessPattern.pad drops an all-zero padding)
        zeros = tuple((b, a) for b, a in pad)
        return TensorAccessPattern(tap.tensor_dims, tap.offset, tap.sizes, tap.strides, zeros)
    return tap.pad(pad) if pad else tap


def packet_flow(module: M.Module, pkt_id: int, src: tuple[int, int], channel: int,
                dsts: list[tuple[int, int, int]]) -> None:
    """A packet flow from tile ``src``'s DMA ``channel`` to ``dsts`` (column, row, DMA channel) added to ``module``."""
    module.devices[0].packet_flows.append(
        M.PacketFlow(pkt_id, (src, "DMA", channel), [((c, r), "DMA", ch) for c, r, ch in dsts]))

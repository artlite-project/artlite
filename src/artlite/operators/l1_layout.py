"""Explicit L1 addresses for a design's core buffers.

Core data memory behaves like four 16 KB regions of two interleaved banks
(``CONFLICT_DM_BANK_2i/2i+1`` count region i). aiecc places buffers without
knowing which ones a hot loop streams together, and two streams in one region
conflict every cycle (GemmQ's MAC: 222 of 900 cycles per k-tile). IRON's
``ObjectFifo`` has no placement option, so ``pin_l1_buffers`` edits the resolved
module: ``aie-objectfifo-split`` turns every FIFO into per-tile pools, a pinned
pool gets its own ``aie.buffer``s with an ``address`` (``aie-objectfifo-allocate``
keeps buffers a pool already names; aiecc's rerun of the split is a no-op), and a
worker ``Buffer`` gets an ``address`` attribute. aiecc places everything else
(stack, other buffers) in the gaps. The resulting addresses are in
``design.mlir.prj/checked_bank_placement.mlir`` of the RTC cache directory (kept with ``ARTLITE_PROFILE``, which
makes aiecc keep its intermediates).

The same pass gives the memtiles' pools other forms: one buffer for a deep pool (``walk_pools``), an object whose parts
leave in a walk each (``walk_parts``), an object kept for many passes as a ring of pieces (``ring_pools``), a split or
joined object whose parts the whole side's stream interleaves (``interleave_pools``).
"""

import contextlib
import math
import re
from collections.abc import Callable

from aie import ir
from aie.dialects import aie
from aie.dialects._aie_enum_gen import ObjectFifoRole
from aie.passmanager import PassManager

from ..txn import HardwareLimitError
from .mlir_util import device_op

L1_BYTES = 0x10000  # a core's data memory
L1_ALIGN = 64  # a 128-byte vector load needs 64-byte alignment: an unaligned address is silently rounded down
REGION = 0x4000  # four regions of two interleaved banks: the stack in region 0, streams of one loop in different ones


def align64(nbytes: int) -> int:
    """``nbytes`` rounded up to a whole ``L1_ALIGN`` (a buffer's place in a layout)."""
    return -(-nbytes // L1_ALIGN) * L1_ALIGN


def pin_l1_buffers(
    module: ir.Module,
    *,
    fifo: Callable[[str, int], list[int] | None],
    buffer: Callable[[str], int | None] | None = None,
) -> int:
    """Pin core-tile buffers of ``module`` in place; returns the number of FIFO pools pinned.

    fifo(fifo name, depth): byte addresses of the pool's buffers on a core tile (None: leave
    it to aiecc); buffer(symbol name): byte address of a worker buffer (None: leave it). Per core tile the pinned
    buffers must be ``L1_ALIGN``-aligned, inside L1 and pairwise disjoint (HardwareLimitError naming them)."""
    pinned = 0
    placed: dict[tuple[int, int], list[tuple[str, int, int]]] = {}  # core tile -> (name, address, bytes) pinned
    with module.context, ir.Location.unknown():
        PassManager.parse("builtin.module(aie-place-tiles,aie.device(aie-objectfifo-split))").run(module.operation)
        device = device_op(module)
        i32 = ir.IntegerType.get_signless(32)
        for op in list(device.regions[0].blocks[0].operations):
            if isinstance(op, aie.ObjectFifoPoolOp) and "fifoName" in op.attributes:
                if not op.tile.owner.opview.is_core_tile():
                    continue
                depth = ir.IntegerAttr(op.attributes["depth"]).value
                addrs = fifo(ir.StringAttr(op.attributes["fifoName"]).value, depth)
                if addrs is None:
                    continue
                if len(addrs) != depth:
                    raise HardwareLimitError(f"FIFO {ir.StringAttr(op.attributes['fifoName']).value}: depth {depth}, "
                                             f"{len(addrs)} pinned addresses {addrs}")
                base = ir.StringAttr(op.attributes["sym_name"]).value.removesuffix("__pool")
                names = []
                nbytes = _nbytes(ir.TypeAttr(op.attributes["elemType"]).value)
                for i, addr in enumerate(addrs):
                    placed.setdefault(_tile(op), []).append((f"{base}__buf{i}", addr, nbytes))
                    aie.BufferOp(ir.TypeAttr(op.attributes["elemType"]).value, op.tile, sym_name=f"{base}__buf{i}",
                                 address=addr, ip=ir.InsertionPoint(op))
                    names.append(f"{base}__buf{i}")
                op.attributes["buffers"] = ir.ArrayAttr.get([ir.FlatSymbolRefAttr.get(n) for n in names])
                pinned += 1
            elif buffer is not None and isinstance(op, aie.BufferOp) and "sym_name" in op.attributes:
                addr = buffer(ir.StringAttr(op.attributes["sym_name"]).value)
                if addr is not None:
                    op.attributes["address"] = ir.IntegerAttr.get(i32, addr)
                    if op.tile.owner.opview.is_core_tile():
                        placed.setdefault(_tile(op), []).append(
                            (ir.StringAttr(op.attributes["sym_name"]).value, addr, _nbytes(op.results[0].type)))
    check_placement(placed)
    return pinned


def walk_pools(module: ir.Module, fifos: set[str]) -> int:
    """Make the memtile pools of the FIFOs ``fifos`` (their names) of ``module`` contiguous: one buffer of their objects
    side by side, which one iterating BD a side walks (MLIR-AIE's ``contiguous`` pool), so that a pool of any depth (at
    most the locks' largest value, 63) takes two of the memtile's BDs instead of one per object and end. Returns the
    number of pools made contiguous."""
    walked = 0
    with module.context, ir.Location.unknown():
        PassManager.parse("builtin.module(aie-place-tiles,aie.device(aie-objectfifo-split))").run(module.operation)
        for op in device_op(module).regions[0].blocks[0].operations:
            if (isinstance(op, aie.ObjectFifoPoolOp) and "fifoName" in op.attributes and op.tile.owner.opview.is_mem_tile()
                    and ir.StringAttr(op.attributes["fifoName"]).value in fifos):
                op.attributes["contiguous"] = ir.UnitAttr.get()
                walked += 1
    return walked


def interleave_pools(module: ir.Module, fifos: set[str], row: int) -> int:
    """Make the whole side of the memtile pools of the FIFOs ``fifos`` (their names) of ``module``, split between or
    joined from consumers of equal parts, stream the parts' rows of ``row`` elements in turn (row 0 of every part, then
    row 1 of every part, ..), while each part lies contiguous in the object and leaves or arrives in its own walk. So a
    shim reads or writes whole rows of a matrix whose column blocks different cores own, in one run each. The pool
    becomes one buffer per object of its depth and DMA programs of this function: the whole side a BD for all rows but
    the last and one per part's last row, which gives that part its lock; the parts a BD each. Returns the number of
    pools."""
    done: dict[tuple[int, int], tuple[ir.Value, list]] = {}  # (a memtile's channels: direction, endpoint, BDs)
    changed = 0
    with module.context, ir.Location.unknown():
        PassManager.parse("builtin.module(aie-place-tiles,aie.device(aie-objectfifo-split))").run(module.operation)
        ops = list(device_op(module).regions[0].blocks[0].operations)
        pools = [op for op in ops if isinstance(op, aie.ObjectFifoPoolOp) and "fifoName" in op.attributes
                 and op.tile.owner.opview.is_mem_tile() and _str(op, "fifoName") in fifos]
        of_pool: dict[str, list[ir.Operation]] = {}  # (a pool's DMA ends)
        for op in ops:
            if isinstance(op, aie.ObjectFifoDmaEndpointOp):
                of_pool.setdefault(ir.FlatSymbolRefAttr(op.attributes["pool"]).value, []).append(op)
        for pool in pools:
            name, ip = _str(pool, "sym_name"), ir.InsertionPoint(pool)
            segments = {_str(s, "sym_name"): (ir.IntegerAttr(s.attributes["offset"]).value,
                                              ir.IntegerAttr(s.attributes["size"]).value)
                        for s in pool.regions[0].blocks[0].operations}
            ends = of_pool[name]
            used = {_str(e, "sym_name"): [ir.FlatSymbolRefAttr(a).value for a in ir.ArrayAttr(e.attributes["segments"])]
                    for e in ends}
            (whole,) = [e for e in ends if len(used[_str(e, "sym_name")]) == len(segments)]
            parts = [e for e in ends if e != whole]
            n, z = len(parts), next(iter(segments.values()))[1]
            rows = z // row
            assert n == len(segments) > 1 and z % row == 0 and rows > 1 and all(s[1] == z for s in segments.values()), name
            split = ir.IntegerAttr(whole.attributes["role"]).value == ObjectFifoRole.Fill
            elems = ir.TypeAttr(pool.attributes["elemType"]).value
            walks = {_str(e, "sym_name"): _walks(e)[0] if "dimensions" in e.attributes else None for e in parts}
            chains = {_str(e, "sym_name"): [] for e in ends}  # (buffer, offset, elements, walk, lock taken, lock given)
            for b in range(ir.IntegerAttr(pool.attributes["depth"]).value):
                buf = aie.BufferOp(elems, pool.tile, sym_name=f"{name}__il{b}", ip=ip)

                # (one lock of the whole side, taken at its first BD when every part has given its unit; one of each
                # part's, which the whole side gives after that part's last row: no part takes another's unit)
                one = aie.LockOp(pool.tile, init=n if split else 0, sym_name=f"{name}__one_{b}", ip=ip)
                last = aie.LockOp(pool.tile, init=0, sym_name=f"{name}__last_{b}", ip=ip)  # (a BD takes and gives one)
                each = [aie.LockOp(pool.tile, init=0 if split else 1, sym_name=f"{name}__part{r}_{b}", ip=ip)
                        for r in range(n)]
                walk = [(rows - 1, row), (n, z), (row, 1)]
                chain = chains[_str(whole, "sym_name")]
                chain.append((buf, 0, (rows - 1) * n * row, walk, (one, n), (last, n)))
                chain += [(buf, r * z + (rows - 1) * row, row, None, (last, 1), (each[r], 1)) for r in range(n)]
                for e in parts:
                    (part,) = used[_str(e, "sym_name")]
                    offset = segments[part][0]
                    r = offset // z
                    chains[_str(e, "sym_name")].append((buf, offset, z, walks[_str(e, "sym_name")], (each[r], 1), (one, 1)))
            tile = _tile(pool)
            channels = done.setdefault(tile, (pool.tile, []))[1]
            whole_name = _str(whole, "sym_name")
            for e in ends:
                end = _str(e, "sym_name")
                into = split == (end == whole_name)  # (S2MM)
                channels.append((aie.DMAChannelDir.S2MM if into else aie.DMAChannelDir.MM2S, end, chains[end]))
                e.erase()
                aie.RouteEndpointOp(end, pool.tile, aie.WireBundle.DMA, ip=ip)
            pool.erase()
            changed += 1
        for tile, channels in done.values():
            with ir.InsertionPoint.at_block_terminator(device_op(module).regions[0].blocks[0]):
                _chain_program(tile, channels)
    return changed


def _chain_program(tile: ir.Value, channels: list[tuple]) -> None:
    """A memtile's DMA programs: per channel (direction, its route endpoint's name, BDs) its BDs in turn, forever; a BD:
    (buffer, offset, elements, walk or None, (lock, units) it takes, (lock, units) it gives)."""

    @aie.memtile_dma(tile)
    def program(block: object) -> None:
        starts = [sum(len(c[2]) + 1 for c in channels[:i]) for i in range(len(channels) + 1)]
        for i, (direction, channel, bds) in enumerate(channels):
            at = starts[i]
            with block[at] if i else contextlib.nullcontext():
                aie.dma_start(direction, channel, dest=block[at + 1], chain=block[starts[i + 1]])
            for q, (buf, offset, size, walk, take, give) in enumerate(bds):
                with block[at + 1 + q]:
                    aie.use_lock(take[0], aie.LockAction.AcquireGreaterEqual, take[1])
                    kw = {"sizes": [d for d, _ in walk], "strides": [s for _, s in walk]} if walk else {}
                    aie.dma_bd(buf, offset=offset, transfer_len=size, **kw)
                    aie.use_lock(give[0], aie.LockAction.Release, give[1])
                    aie.next_bd(block[at + 1 + (q + 1) % len(bds)])
        with block[starts[-1]]:
            aie.EndOp()


def walk_parts(module: ir.Module, fifos: set[str], parts: list[tuple[int, list[tuple[int, int]]]]) -> int:
    """Give the memtile pools of the FIFOs ``fifos`` (their names) of ``module``, each with one consumer, a walk per part
    of their objects: ``parts``, in order (its elements, the (size, stride) pairs it leaves in, outermost first; an IRON
    ``to_stream`` is one walk over the whole object). A part is a segment with locks of its own: it leaves while the next
    one arrives. Returns the number of pools."""
    changed = 0
    with module.context, ir.Location.unknown():
        PassManager.parse("builtin.module(aie-place-tiles,aie.device(aie-objectfifo-split))").run(module.operation)
        ops = list(device_op(module).regions[0].blocks[0].operations)
        for pool in ops:
            if not (isinstance(pool, aie.ObjectFifoPoolOp) and "fifoName" in pool.attributes
                    and pool.tile.owner.opview.is_mem_tile() and _str(pool, "fifoName") in fifos):
                continue
            name, block = _str(pool, "sym_name"), pool.regions[0].blocks[0]
            old = list(block.operations)
            assert sum(ir.IntegerAttr(s.attributes["size"]).value for s in old) == sum(n for n, _ in parts), name
            for s in old:
                s.erase()
            at = 0
            for i, (n, _) in enumerate(parts):
                aie.ObjectFifoSegmentOp(f"part{i}", at, n, ip=ir.InsertionPoint(block))
                at += n
            fill, drain = sorted((op for op in ops if isinstance(op, aie.ObjectFifoDmaEndpointOp)
                                  and ir.FlatSymbolRefAttr(op.attributes["pool"]).value == name),
                                 key=lambda op: ir.IntegerAttr(op.attributes["role"]).value == ObjectFifoRole.Drain)
            for end in (fill, drain):
                end.attributes["segments"] = ir.ArrayAttr.get([ir.FlatSymbolRefAttr.get(f"part{i}")
                                                               for i in range(len(parts))])
            drain.attributes["dimensions"] = _walks_attr([w for _, w in parts])
            changed += 1
    return changed


def ring_pools(module: ir.Module, fifos: set[str], pieces: int) -> int:
    """Make the memtile pools of the FIFOs ``fifos`` (their names) of ``module`` rings: the pool's one object, split
    between consumers that each read their part ``repeat_count`` times, in ``pieces`` pieces a part (its outermost walk
    dimension divided; the stream that fills it: piece 0 of every part, then piece 1 of every part, ..). A piece has
    locks of its own: the fill waits for that piece's last read alone, and the reads for that piece's fill. So the next
    object comes in behind the last pass over this one, and its first pass follows the fill, in memory that holds no
    second object. The drains are DMA programs of this function (a BD per piece, looping: MLIR-AIE repeats an object's
    segments one by one, not in turn), their channels MLIR-AIE's choice. Returns the number of rings."""
    rings = 0
    with module.context, ir.Location.unknown():
        PassManager.parse("builtin.module(aie-place-tiles,aie.device(aie-objectfifo-split))").run(module.operation)
        ops = list(device_op(module).regions[0].blocks[0].operations)
        pools = [op for op in ops if isinstance(op, aie.ObjectFifoPoolOp) and "fifoName" in op.attributes
                 and op.tile.owner.opview.is_mem_tile() and _str(op, "fifoName") in fifos]
        ends: dict[str, list[ir.Operation]] = {}  # (a pool's DMA ends)
        for op in ops:
            if isinstance(op, aie.ObjectFifoDmaEndpointOp):
                ends.setdefault(ir.FlatSymbolRefAttr(op.attributes["pool"]).value, []).append(op)
        for pool in pools:
            name, ip = _str(pool, "sym_name"), ir.InsertionPoint(pool)
            assert ir.IntegerAttr(pool.attributes["depth"]).value == 1, f"{name}: a ring of one object"
            repeat = ir.IntegerAttr(pool.attributes["repeatCount"]).value if "repeatCount" in pool.attributes else 1
            (fill,), drains = ([op for op in ends[name] if ir.IntegerAttr(op.attributes["role"]).value == role]
                               for role in (ObjectFifoRole.Fill, ObjectFifoRole.Drain))
            old = list(pool.regions[0].blocks[0].operations)
            sizes = [ir.IntegerAttr(s.attributes["size"]).value for s in old]
            walks = _walks(fill)
            assert len(old) == len(drains) == len(walks) and all(z % pieces == 0 for z in sizes) and \
                all(w[0][0] % pieces == 0 for w in walks), f"{name}: parts of {pieces} equal pieces"
            parts = [_str(s, "sym_name") for s in old]
            for s in old:
                s.erase()
            elems = ir.TypeAttr(pool.attributes["elemType"]).value
            buf = aie.BufferOp(elems, pool.tile, sym_name=f"{name}__ring", ip=ip)
            pool.attributes["buffers"] = ir.ArrayAttr.get([ir.FlatSymbolRefAttr.get(f"{name}__ring")])
            cells, at = {}, 0  # (part, piece) -> offset, its locks
            for q in range(pieces):
                for r, z in enumerate(sizes):
                    locks = [aie.LockOp(pool.tile, init=v, sym_name=f"{name}__{side}_{r}_{q}", ip=ip)
                             for side, v in (("free", repeat), ("full", 0))]
                    aie.ObjectFifoSegmentOp(f"{parts[r]}_{q}", at, z // pieces, produceLock=f"{name}__free_{r}_{q}",
                                            consumeLock=f"{name}__full_{r}_{q}", manualDrain=True,
                                            ip=ir.InsertionPoint(pool.regions[0].blocks[0]))
                    cells[r, q] = at, *locks
                    at += z // pieces
            fill.attributes["segments"] = ir.ArrayAttr.get([ir.FlatSymbolRefAttr.get(f"{p}_{q}") for q in range(pieces)
                                                            for p in parts])
            fill.attributes["dimensions"] = _walks_attr([[(w[0][0] // pieces, w[0][1]), *w[1:]] for _ in range(pieces)
                                                         for w in walks])
            chains = []
            for end in drains:
                (part,) = [ir.FlatSymbolRefAttr(a).value for a in ir.ArrayAttr(end.attributes["segments"])] \
                    if "segments" in end.attributes else parts  # (one consumer: the whole object)
                assert "dimensions" not in end.attributes, f"{name}: parts read as they lie"
                chains.append((_str(end, "sym_name"), parts.index(part)))
                end.erase()
                aie.RouteEndpointOp(chains[-1][0], pool.tile, aie.WireBundle.DMA, ip=ip)

            with ir.InsertionPoint.at_block_terminator(device_op(module).regions[0].blocks[0]):
                _drain_program(pool.tile, buffer=buf, channels=chains,
                               cells=[[(*cells[r, q], sizes[r] // pieces) for q in range(pieces)] for _, r in chains])
            rings += 1
    return rings


def _drain_program(tile: ir.Value, *, buffer: aie.BufferOp, channels: list[tuple[str, int]],
                   cells: list[list[tuple[int, aie.LockOp, aie.LockOp, int]]]) -> None:
    """A memtile's MM2S programs: per channel (its route endpoint's name first) its cells (offset, free lock, full lock,
    elements) in turn, forever: a BD each, one unit of ``full`` taken and one of ``free`` given back."""

    @aie.memtile_dma(tile)
    def program(block: object) -> None:
        n = len(cells[0]) + 1  # (blocks per channel: its start, its BDs)
        for i, ((channel, _), bds) in enumerate(zip(channels, cells)):
            with block[i * n] if i else contextlib.nullcontext():
                aie.dma_start(aie.DMAChannelDir.MM2S, channel, dest=block[i * n + 1], chain=block[(i + 1) * n])
            for q, (offset, free, full, size) in enumerate(bds):
                with block[i * n + 1 + q]:
                    aie.use_lock(full, aie.LockAction.AcquireGreaterEqual)
                    aie.dma_bd(buffer, offset=offset, transfer_len=size)
                    aie.use_lock(free, aie.LockAction.Release)
                    aie.next_bd(block[i * n + 1 + (q + 1) % len(bds)])
        with block[len(channels) * n]:
            aie.EndOp()


def _str(op: ir.Operation, attribute: str) -> str:
    return ir.StringAttr(op.attributes[attribute]).value


def _walks(end: ir.Operation) -> list[list[tuple[int, int]]]:
    """The walks of a DMA endpoint, one per segment: (size, stride) pairs, outermost first."""
    text = str(end.attributes["dimensions"])
    walks = re.findall(r"\[([^\]]*)\]", text[text.index("[") + 1:text.rindex("]")])
    return [[(int(a), int(b)) for a, b in re.findall(r"size = (\d+), stride = (\d+)", w)] for w in walks]


def _walks_attr(walks: list[list[tuple[int, int]]]) -> ir.Attribute:
    return ir.Attribute.parse("#aie<bd_dim_layout_array_array[" + ", ".join(
        "[" + ", ".join(f"<size = {a}, stride = {b}>" for a, b in w) + "]" for w in walks) + "]>")


def _tile(op: ir.Operation) -> tuple[int, int]:
    tile = op.tile.owner.opview
    return tile.col.value, tile.row.value


def _nbytes(memref: ir.Type) -> int:
    """The bytes of a static memref (0 where its element type has no width)."""
    t = ir.MemRefType(memref)
    return math.prod(t.shape) * getattr(t.element_type, "width", 0) // 8


def check_placement(placed: dict[tuple[int, int], list[tuple[str, int, int]]]) -> None:
    """Per core tile, the pinned buffers (name, address, bytes) are ``L1_ALIGN``-aligned, inside L1 and pairwise
    disjoint; HardwareLimitError naming the buffers. A buffer whose element type has no width counts as 0 bytes (only
    its address is checked)."""
    for tile, buffers in placed.items():
        end, last = 0, None
        for name, addr, nbytes in sorted(buffers, key=lambda b: b[1]):
            if addr % L1_ALIGN:
                raise HardwareLimitError(f"tile {tile}: pinned buffer {name} at {addr:#x} is not {L1_ALIGN}-byte aligned")
            if addr < 0 or addr + nbytes > L1_BYTES:
                raise HardwareLimitError(f"tile {tile}: pinned buffer {name} [{addr:#x}, {addr + nbytes:#x}) is outside "
                                         f"L1 (0 .. {L1_BYTES:#x})")
            if addr < end:
                raise HardwareLimitError(f"tile {tile}: pinned buffers {last[0]} [{last[1]:#x}, {end:#x}) and {name} "
                                         f"[{addr:#x}, {addr + nbytes:#x}) overlap")
            end, last = addr + nbytes, (name, addr)

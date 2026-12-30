"""The memory of a design's FIFOs, as edits of its split model: core buffers at explicit addresses, memtile pools in other
forms.

Core data memory behaves like four 16 KB regions of two interleaved banks (``CONFLICT_DM_BANK_2i/2i+1`` count region i).
``array.alloc`` places buffers without knowing which ones a hot loop streams together, and two streams in one region
conflict every cycle (GemmQ's MAC: 222 of 900 cycles per k-tile). ``pin_l1_buffers`` gives a pool of a FIFO or a worker's
``Buffer`` its addresses; everything else (stack, other buffers) goes into the gaps.

A memtile's pool: one buffer for a deep one (``walk_pools``), an object whose parts leave in a walk each (``walk_parts``),
an object kept for many passes as a ring of pieces (``ring_pools``), a split or joined object whose parts the whole side's
stream interleaves (``interleave_pools``).
"""

from collections.abc import Callable

from ..array import model as M
from ..txn import HardwareLimitError

L1_BYTES = 0x10000  # a core's data memory
L1_ALIGN = 64  # a 128-byte vector load needs 64-byte alignment: an unaligned address is silently rounded down
REGION = 0x4000  # four regions of two interleaved banks: the stack in region 0, streams of one loop in different ones
MEM, CORES = 1, 2  # (a memory tile's row, the first core row)


def _memtile_pools(device: M.Device, fifos: set[str]) -> list[M.Pool]:
    return [p for p in device.pools if p.fifo in fifos and p.tile[1] == MEM]


def _program(device: M.Device, end: M.DmaEnd, bds: list[M.Bd]) -> None:
    """``end`` becomes a channel of the chain ``bds``, repeated for ever, instead of one its pool's objects give."""
    device.dma_ends.remove(end)
    device.route_ends.append(M.RouteEnd(end.name, end.tile, end.channel))
    for i, bd in enumerate(bds):
        bd.next = (i + 1) % len(bds)
    device.chains.append(M.Chain(end.tile, M.S2MM if end.role == "fill" else M.MM2S, end.name, bds))


def align64(nbytes: int) -> int:
    """``nbytes`` rounded up to a whole ``L1_ALIGN`` (a buffer's place in a layout)."""
    return -(-nbytes // L1_ALIGN) * L1_ALIGN


def pin_l1_buffers(module: M.Module, *, fifo: Callable[[str, int], list[int] | None],
                   buffer: Callable[[str], int | None] | None = None) -> int:
    """Pin core-tile buffers of ``module`` in place; returns the number of FIFO pools pinned.

    fifo(fifo name, depth): byte addresses of the pool's buffers on a core tile (None: leave
    it to the allocator); buffer(symbol name): byte address of a worker buffer (None: leave it). Per core tile the pinned
    buffers must be ``L1_ALIGN``-aligned, inside L1 and pairwise disjoint (HardwareLimitError naming them)."""

    device = module.devices[0]
    placed: dict[tuple[int, int], list[tuple[str, int, int]]] = {}
    if buffer is not None:
        for b in device.buffers:
            if (address := buffer(b.name)) is not None:
                b.address = address
                if b.tile[1] >= CORES:
                    placed.setdefault(b.tile, []).append((b.name, address, b.type.nbytes))
    pinned = 0
    for pool in device.pools:
        if pool.tile[1] < CORES or (addresses := fifo(pool.fifo, pool.depth)) is None:
            continue
        if len(addresses) != pool.depth:
            raise HardwareLimitError(f"FIFO {pool.fifo}: depth {pool.depth}, {len(addresses)} pinned addresses "
                                     f"{addresses}")
        base = pool.name.removesuffix("__pool")
        pool.buffers = [f"{base}__buf{i}" for i in range(pool.depth)]
        for name, address in zip(pool.buffers, addresses):
            device.buffers.append(M.Buffer(name, pool.tile, pool.type, address))
            placed.setdefault(pool.tile, []).append((name, address, pool.type.nbytes))
        pinned += 1
    check_placement(placed)
    return pinned


def walk_pools(module: M.Module, fifos: set[str]) -> int:
    """Make the memtile pools of the FIFOs ``fifos`` (their names) of ``module`` contiguous: one buffer of their objects
    side by side, which one iterating BD a side walks (``Pool.contiguous``), so that a pool of any depth (at
    most the locks' largest value, 63) takes two of the memtile's BDs instead of one per object and end. Returns the
    number of pools made contiguous."""
    pools = _memtile_pools(module.devices[0], fifos)
    for pool in pools:
        pool.contiguous = True
    return len(pools)


def interleave_pools(module: M.Module, fifos: set[str], row: int) -> int:
    """Make the whole side of the memtile pools of the FIFOs ``fifos`` (their names) of ``module``, split between or
    joined from consumers of equal parts, stream the parts' rows of ``row`` elements in turn (row 0 of every part, then
    row 1 of every part, ..), while each part lies contiguous in the object and leaves or arrives in its own walk. So a
    shim reads or writes whole rows of a matrix whose column blocks different cores own, in one run each. The pool
    becomes one buffer per object of its depth and DMA programs of this function: the whole side a BD for all rows but
    the last and one per part's last row, which gives that part its lock; the parts a BD each. Returns the number of
    pools."""
    device = module.devices[0]
    pools = _memtile_pools(device, fifos)
    for pool in pools:
        name, n, z = pool.name, len(pool.segments), pool.segments[0].size
        ends = [e for e in device.dma_ends if e.pool == name]
        (whole,) = [e for e in ends if e.segments is None or len(e.segments) == n]
        parts = [e for e in ends if e is not whole]
        assert len(parts) == n and all(s.size == z for s in pool.segments) and z % row == 0 and z > row, name
        rows, split = z // row, whole.role == "fill"
        chains: dict[str, list[M.Bd]] = {e.name: [] for e in ends}
        for b in range(pool.depth):
            buffer = f"{name}__il{b}"
            device.buffers.append(M.Buffer(buffer, pool.tile, pool.type))
            one, last = f"{name}__one_{b}", f"{name}__last_{b}"  # (every part's: read or written; its last row's turn)
            each = [f"{name}__part{r}_{b}" for r in range(n)]
            device.locks += [M.Lock(one, pool.tile, n if split else 0), M.Lock(last, pool.tile, 0),
                             *(M.Lock(k, pool.tile, 0 if split else 1) for k in each)]
            chains[whole.name].append(M.Bd(buffer, 0, (rows - 1) * n * row, [(rows - 1, row), (n, z), (row, 1)],
                                           acquire=(one, n, True), release=(last, n)))
            chains[whole.name] += [M.Bd(buffer, r * z + (rows - 1) * row, row, acquire=(last, 1, True), release=(each[r], 1))
                                   for r in range(n)]
            for e in parts:
                (segment,) = [s for s in pool.segments if s.name in (e.segments or ())]
                chains[e.name].append(M.Bd(buffer, segment.offset, z, e.walks[0] if e.walks else None,
                                           acquire=(each[segment.offset // z], 1, True), release=(one, 1)))
        for e in ends:
            _program(device, e, chains[e.name])
        device.pools.remove(pool)
    return len(pools)


def walk_parts(module: M.Module, fifos: set[str], parts: list[tuple[int, list[tuple[int, int]]]]) -> int:
    """Give the memtile pools of the FIFOs ``fifos`` (their names) of ``module``, each with one consumer, a walk per part
    of their objects: ``parts``, in order (its elements, the (size, stride) pairs it leaves in, outermost first; a FIFO's
    ``to_stream`` is one walk over the whole object). A part is a segment with locks of its own: it leaves while the next
    one arrives. Returns the number of pools."""
    device = module.devices[0]
    pools = _memtile_pools(device, fifos)
    for pool in pools:
        assert sum(s.size for s in pool.segments) == sum(n for n, _ in parts), pool.name
        pool.segments = []
        for i, (n, _) in enumerate(parts):
            pool.segments.append(M.Segment(f"part{i}", sum(s.size for s in pool.segments), n))
        fill, drain = sorted((e for e in device.dma_ends if e.pool == pool.name), key=lambda e: e.role == "drain")
        fill.segments = [s.name for s in pool.segments]
        drain.segments = [s.name for s in pool.segments]
        drain.walks = [[tuple(x) for x in walk] for _, walk in parts]
    return len(pools)


def ring_pools(module: M.Module, fifos: set[str], pieces: int) -> int:
    """Make the memtile pools of the FIFOs ``fifos`` (their names) of ``module`` rings: the pool's one object, split
    between consumers that each read their part ``repeat_count`` times, in ``pieces`` pieces a part (its outermost walk
    dimension divided; the stream that fills it: piece 0 of every part, then piece 1 of every part, ..). A piece has
    locks of its own: the fill waits for that piece's last read alone, and the reads for that piece's fill. So the next
    object comes in behind the last pass over this one, and its first pass follows the fill, in memory that holds no
    second object. The drains are DMA programs of this function (a BD per piece in turn: a pool's own repeat its segments
    one by one). Returns the number of rings."""
    device = module.devices[0]
    pools = _memtile_pools(device, fifos)
    for pool in pools:
        name = pool.name
        assert pool.depth == 1, f"{name}: a ring of one object"
        repeat = 1 if pool.repeat is None else pool.repeat
        ends = [e for e in device.dma_ends if e.pool == name]
        (fill,) = [e for e in ends if e.role == "fill"]
        drains = [e for e in ends if e.role == "drain"]
        sizes = [s.size for s in pool.segments]
        parts = [s.name for s in pool.segments]
        walks = fill.walks
        assert walks is not None, f"{name}: a walk per part"
        assert len(parts) == len(drains) == len(walks) and all(z % pieces == 0 for z in sizes) and \
            all(w[0][0] % pieces == 0 for w in walks), f"{name}: parts of {pieces} equal pieces"
        ring = f"{name}__ring"
        device.buffers.append(M.Buffer(ring, pool.tile, pool.type))
        pool.buffers = [ring]
        pool.segments = []
        cells: dict[tuple[int, int], tuple[int, str, str]] = {}  # (part, piece) -> offset, its locks
        at = 0
        for q in range(pieces):
            for r, z in enumerate(sizes):
                free, full = f"{name}__free_{r}_{q}", f"{name}__full_{r}_{q}"
                device.locks += [M.Lock(free, pool.tile, repeat), M.Lock(full, pool.tile, 0)]
                pool.segments.append(M.Segment(f"{parts[r]}_{q}", at, z // pieces, free, full))
                cells[r, q] = at, free, full
                at += z // pieces
        fill.segments = [f"{p}_{q}" for q in range(pieces) for p in parts]
        fill.walks = [[(w[0][0] // pieces, w[0][1]), *w[1:]] for _ in range(pieces) for w in walks]
        for end in drains:
            (part,) = parts if end.segments is None else end.segments
            assert end.walks is None, f"{name}: parts read as they lie"
            r = parts.index(part)
            bds = []
            for q in range(pieces):
                offset, free, full = cells[r, q]
                bds.append(M.Bd(ring, offset, sizes[r] // pieces, acquire=(full, 1, True), release=(free, 1)))
            _program(device, end, bds)
    return len(pools)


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
                assert last is not None  # (end > 0: a buffer lies before)
                raise HardwareLimitError(f"tile {tile}: pinned buffers {last[0]} [{last[1]:#x}, {end:#x}) and {name} "
                                         f"[{addr:#x}, {addr + nbytes:#x}) overlap")
            end, last = addr + nbytes, (name, addr)

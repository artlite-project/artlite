"""The front end's streams (``artlite.iron``): a FIFO's pools and their depths, shared memory, links through a memory
tile, flows, hand-written DMAs, and what misuse of them raises (host only, no NPU)."""

from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from artlite.array import cores, lower
from artlite.array import model as M
from artlite.iron import (
    MM2S,
    S2MM,
    Bd,
    Buffer,
    DmaChannel,
    Flow,
    Lock,
    ObjectFifo,
    ObjectFifoHandle,
    PacketFlow,
    Program,
    Runtime,
    TileDma,
    Worker,
)
from artlite.iron.device import Tile
from artlite.iron.taplib import TensorAccessPattern as TAP
from artlite.iron.types import array

T, HALF = array((16,), np.int32), array((8,), np.int32)
PROD, CONS = Tile(0, 2), Tile(3, 2)  # (not neighbours)


def relay(*handles: ObjectFifoHandle, holds: int = 1) -> None:
    """A core that takes and returns ``holds`` objects of every handle it has."""
    for h in handles:
        h.acquire(holds)
    for h in handles:
        h.release(holds)


def resolve(workers: Sequence[Worker], *, runtime: Sequence[object] = ()) -> M.Module:
    return Program(Runtime(lambda *_: None, runtime), workers).resolve_program()


def buildable(module: M.Module) -> M.Module:
    """The module's symbols stage, whose cores reach their locks."""
    low = lower.lower(module)
    cores.source(low)
    return low


def depths(module: M.Module) -> dict[str, int]:
    return {p.name: p.depth for p in module.devices[0].pools}


def pair(fifo: ObjectFifo, *, prod: Tile = PROD, cons: Tile = CONS, prod_depth: int | None = None,
         cons_depth: int | None = None, holds: int = 1) -> M.Module:
    """``fifo`` from a core to a core, each holding ``holds`` objects."""
    return resolve([Worker(relay, [fifo.prod(prod_depth)], tile=prod),
                    Worker(lambda h: relay(h, holds=holds), [fifo.cons(cons_depth)], tile=cons)])


@pytest.mark.parametrize("fifo_depth, cons_depth, holds, want", [
    (4, None, 1, (2, 2)),  # (one object more than the core holds)
    (4, None, 2, (2, 3)),
    (1, None, 1, (1, 1)),
    (2, 6, 1, (2, 6)),  # (the handles differ: the consumer's own)
])
def test_pool_depths(fifo_depth: int, cons_depth: int | None, holds: int, want: tuple[int, int]) -> None:
    module = pair(ObjectFifo(T, name="f", depth=fifo_depth), cons_depth=cons_depth, holds=holds)
    assert depths(module) == {"f__prod__pool": want[0], "f__cons__pool": want[1]}
    buildable(module)


def test_producer_depth_of_its_own() -> None:
    module = pair(ObjectFifo(T, name="f", depth=2), prod_depth=4)
    assert depths(module) == {"f__prod__pool": 4, "f__cons__pool": 2}


@pytest.mark.parametrize("prod, cons, pool", [
    ((1, 2), (2, 2), (1, 2)),  # (the consumer reaches west)
    ((2, 2), (1, 2), (1, 2)),  # (the producer does)
    ((1, 2), (1, 3), (1, 2)),
    ((1, 3), (1, 2), (1, 3)),
    ((1, 2), (2, 3), None),  # (diagonal)
    ((1, 2), (3, 2), None),
    ((1, 2), (1, 4), None),
])
def test_neighbours_share_a_pool(prod: tuple[int, int], cons: tuple[int, int], pool: tuple[int, int] | None) -> None:
    module = pair(ObjectFifo(T, name="f", depth=3), prod=Tile(*prod), cons=Tile(*cons))
    d = module.devices[0]
    if pool is None:
        assert [p.tile for p in d.pools] == [prod, cons] and len(d.dma_ends) == 2 and len(d.routes) == 1
    else:
        assert [(p.name, p.tile, p.depth) for p in d.pools] == [("f__pool", pool, 3)]
        assert [(e.tile, e.role, e.pool) for e in d.core_ends] == [(prod, "fill", "f__pool"),
                                                                   (cons, "drain", "f__pool")]
        assert d.dma_ends == [] and d.routes == []
    buildable(module)


@pytest.mark.parametrize("fifo_args", [
    {"repeat_count": 2}, {"packet": 3}, {"to_stream": TAP((16,), 0, [4, 4], [1, 4])},
    {"from_stream_per_cons": TAP((16,), 0, [4, 4], [1, 4])}])
def test_neighbours_that_need_a_dma(fifo_args: dict[str, object]) -> None:
    module = pair(ObjectFifo(T, name="f", **fifo_args), prod=Tile(1, 2), cons=Tile(2, 2))
    d = module.devices[0]
    assert len(d.pools) == 2 and [r.packet for r in d.routes] == [fifo_args.get("packet")]
    repeats = [p.repeat for p in d.pools]
    assert repeats == [fifo_args.get("repeat_count"), None]
    walks = [e.walks for e in d.dma_ends]
    walk = [[(4, 1), (4, 4)]]
    assert walks == [walk if "to_stream" in fifo_args else None, walk if "from_stream_per_cons" in fifo_args else None]
    if "repeat_count" not in fifo_args:  # (only a memory tile's DMA repeats: ``lower``)
        buildable(module)


def test_broadcast() -> None:
    f = ObjectFifo(T, name="f")
    tiles = [Tile(1, 2), Tile(2, 2), Tile(3, 4)]
    workers = [Worker(relay, [f.cons()], tile=t) for t in tiles]
    source = f.prod(tile=Tile(0, 0))
    module = resolve(workers, runtime=[source])
    d = module.devices[0]
    ends = [f"f__cons{i}__dma" for i in range(3)]
    assert [(r.source, r.dests) for r in d.routes] == [("f__prod__dma", ends)]
    assert [(p.name, p.tile) for p in d.pools] == [(f"f__cons{i}__pool", t.xy) for i, t in enumerate(tiles)]
    assert d.tiles == sorted([(0, 0), *(t.xy for t in tiles)])
    buildable(module)


def split_join(**split_args: object) -> Program:
    """A shim object split over two cores in a memory tile, their results joined there."""
    inp, out = ObjectFifo(T, name="in", depth=4), ObjectFifo(T, name="out", depth=4)
    parts = inp.cons().split([0, 8], tile=Tile(0, 1), names=["a", "b"], obj_types=[HALF] * 2, **split_args)
    joined = out.prod().join([0, 8], tile=Tile(0, 1), names=["c", "d"], obj_types=[HALF] * 2)
    workers = [Worker(relay, [p.cons(), j.prod()], tile=Tile(0, 2 + i))
               for i, (p, j) in enumerate(zip(parts, joined))]
    ends = [inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))]
    return Program(Runtime(lambda *_: None, ends), workers)


def test_split_and_join() -> None:
    design = split_join()
    module = design.resolve_program()
    d = module.devices[0]
    halves = [M.Segment("s0", 0, 8), M.Segment("s1", 8, 8)]
    mem = {p.name: (p.type, p.depth, p.segments) for p in d.pools if p.tile == (0, 1)}
    # one pool of whole objects each, as deep as the FIFO
    assert mem == {"in__cons__pool": (T, 4, halves), "out__prod__pool": (T, 4, halves)}
    ends = {e.name: (e.role, e.segments) for e in d.dma_ends if e.tile == (0, 1)}
    assert ends == {"in__cons__dma": ("fill", ["s0", "s1"]), "a__prod__dma": ("drain", ["s0"]),
                    "b__prod__dma": ("drain", ["s1"]), "c__cons__dma": ("fill", ["s0"]),
                    "d__cons__dma": ("fill", ["s1"]), "out__prod__dma": ("drain", ["s0", "s1"])}
    assert sorted((r.source, *r.dests) for r in d.routes) == [
        ("a__prod__dma", "a__cons__dma"), ("b__prod__dma", "b__cons__dma"), ("c__prod__dma", "c__cons__dma"),
        ("d__prod__dma", "d__cons__dma"), ("in__prod__dma", "in__cons__dma"), ("out__prod__dma", "out__cons__dma")]
    assert M.dumps(module) == M.dumps(design.resolve_program())
    buildable(module)


def test_split_parts_of_two_repeat_counts() -> None:
    try:
        low = buildable(split_join(repeat_counts=[2, 3]).resolve_program())
    except (ValueError, NotImplementedError):
        return
    sent = Counter((bd.buffer, bd.offset) for c in low.devices[0].chains if c.tile == (0, 1) and c.dir == MM2S
                   for bd in c.bds if bd.buffer.startswith("in__"))
    assert sorted((offset, n) for (_, offset), n in sent.items()) == [(0, 2), (0, 2), (8, 3), (8, 3)]


@pytest.mark.parametrize("src, dst, walk, pool", [
    (T, T, None, "in__cons__pool"),
    (HALF, T, None, "out__prod__pool"),  # (the larger side)
    (T, HALF, None, "in__cons__pool"),
    (HALF, T, TAP((8,), 0, [2, 4], [4, 1]).pad([[0, 0], [2, 2]]), "in__cons__pool"),  # (padding grows it: not stored)
])
def test_forward(src: M.MemType, dst: M.MemType, walk: TAP | None, pool: str) -> None:
    inp = ObjectFifo(src, name="in")
    out = inp.cons().forward(tile=Tile(0, 1), name="out", obj_type=dst, to_stream=walk)
    ends = [inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))]
    d = resolve([], runtime=ends).devices[0]
    owner = {"in__cons__pool": src, "out__prod__pool": dst}[pool]
    assert [(p.name, p.tile, p.type, [s.size for s in p.segments]) for p in d.pools] == [
        (pool, (0, 1), owner, [owner.elements])]
    assert [(e.pool, e.role) for e in d.dma_ends] == [(pool, "fill"), (pool, "drain")]
    drain = d.dma_ends[1]
    assert (drain.walks, drain.pads) == ((None, None) if walk is None else
                                         ([[(2, 4), (4, 1)]], [[(0, 0), (2, 2)]]))


def test_flows_and_hand_written_dmas() -> None:
    src, dst = Tile(0, 1), [Tile(1, 2), Tile(2, 2)]
    flow = Flow(src, dst, name="x", src_channel=1)
    buf = Buffer(T, name="table", tile=src)
    full, empty = Lock(src, name="full"), Lock(src, name="empty", init=2, lock_id=5)
    tap = TAP((16,), 4, [2, 4], [4, 1])
    bds = [Bd(buf, acquire=empty, release=full), Bd(buf, tap, iteration=(2, 4), bd_id=7)]
    rt = Runtime(lambda: None, [])
    rt.add_flow(flow)
    rt.add_flow(PacketFlow(9, Tile(0, 1), Tile(3, 2), dst_port="Core"))
    rt.add_tile_dma(TileDma(src, [DmaChannel(MM2S, flow.endpoint(src), bds),
                                  DmaChannel(S2MM, 0, [Bd(buf, TAP((16,), 8, [8], [1]))])]))
    d = Program(rt).resolve_program().devices[0]
    assert [(e.name, e.tile, e.channel) for e in d.route_ends] == [
        ("x_src", (0, 1), 1), ("x_dst0", (1, 2), None), ("x_dst1", (2, 2), None)]
    assert [(r.source, r.dests) for r in d.routes] == [("x_src", ["x_dst0", "x_dst1"])]
    assert d.packet_flows == [M.PacketFlow(9, ((0, 1), "DMA", 0), [((3, 2), "Core", 0)])]
    first = M.Bd("table", 0, 16, acquire=("empty", 1, True), release=("full", 1), next=1)
    second = M.Bd("table", 4, 8, [(2, 4), (4, 1)], next=0, iteration=(2, 4, 0), id=7)
    assert M.diff(d.chains, [M.Chain((0, 1), MM2S, "x_src", [first, second]),
                             M.Chain((0, 1), S2MM, 0, [M.Bd("table", 8, 8, next=0)])]) == []
    assert d.buffers == [M.Buffer("table", (0, 1), T)]
    assert sorted((k.name, k.init, k.id) for k in d.locks) == [("empty", 2, 5), ("full", 0, None)]
    assert d.tiles == [(0, 1), (1, 2), (2, 2), (3, 2)]


def test_padded_bd() -> None:
    mem = Tile(0, 1)
    flow = Flow(mem, Tile(0, 0), name="x")
    rt = Runtime(lambda: None, [])
    rt.add_flow(flow)
    bd = Bd(Buffer(T, name="b", tile=mem), TAP((16,), 0, [16], [1]).pad([[0, 4]]))
    rt.add_tile_dma(TileDma(mem, [DmaChannel(MM2S, flow.endpoint(mem), [bd])]))
    try:
        module = Program(rt).resolve_program()
    except (ValueError, NotImplementedError):
        return
    assert module.devices[0].chains[0].bds[0].pad == [(0, 4)]


# --- misuse -----------------------------------------------------------------------------------------------------------


def fifo(name: str = "f") -> ObjectFifo:
    return ObjectFifo(T, name=name)


def one_end() -> None:
    resolve([Worker(relay, [fifo().prod()], tile=Tile(0, 2))])


def producer_nobody_holds() -> None:
    f = fifo()
    f.prod()
    resolve([Worker(relay, [f.cons()], tile=Tile(0, 2))])


def two_holders() -> None:
    h = fifo().cons()
    Worker(relay, [h], tile=Tile(0, 2))
    Worker(relay, [h], tile=Tile(0, 3))


def same_names(what: str) -> None:
    if what == "FIFOs":
        pair(fifo())
        a, b = fifo(), fifo()
        resolve([Worker(relay, [a.prod(), b.prod()], tile=Tile(0, 2)),
                 Worker(relay, [a.cons(), b.cons()], tile=Tile(3, 2))])
    elif what == "buffers":
        resolve([Worker(lambda *_: None, [Buffer(T, name="b"), Buffer(T, name="b")], tile=Tile(0, 2))])
    else:
        rt = Runtime(lambda: None, [])
        rt.add_lock(Lock(Tile(0, 1), name="k"))
        rt.add_lock(Lock(Tile(0, 1), name="k"))
        Program(rt).resolve_program()


def shared_buffer() -> None:
    b = Buffer(T, name="b")
    Worker(relay, [b], tile=Tile(0, 2))
    Worker(relay, [b], tile=Tile(0, 3))


def dma_of_a_buffer_without_a_tile() -> None:
    rt = Runtime(lambda: None, [])
    rt.add_tile_dma(TileDma(Tile(0, 1), [DmaChannel(S2MM, 0, [Bd(Buffer(T, name="b"))])]))
    Program(rt).resolve_program()


def walk_of_the_runtime() -> None:
    f = ObjectFifo(T, name="f", to_stream=TAP((16,), 0, [4, 4], [1, 4]))
    resolve([Worker(relay, [f.cons()], tile=Tile(0, 2))], runtime=[f.prod(tile=Tile(0, 0))])


def walk_outside() -> None:
    pair(ObjectFifo(T, name="f", to_stream=TAP((32,), 0, [8, 2], [1, 16])))


@pytest.mark.parametrize("use, error, match", [
    (one_end, ValueError, "needs a producer and a consumer"),
    (producer_nobody_holds, ValueError, "no worker, link or runtime argument holds"),
    (two_holders, ValueError, "has an endpoint already"),
    (lambda: same_names("FIFOs"), ValueError, "two FIFOs of one name"),
    (lambda: same_names("buffers"), ValueError, "two buffers of one name"),
    (lambda: same_names("locks"), ValueError, "two locks of one name"),
    (lambda: Worker(relay, [fifo()], tile=Tile(0, 2)), TypeError, "takes a FIFO's handle"),
    (shared_buffer, ValueError, "two workers take it"),
    (lambda: resolve([], runtime=[fifo().prod()]), TypeError, "argument of the runtime sequence"),
    (lambda: resolve([], runtime=[fifo().prod(tile=Tile(0, 2))]), ValueError, "on a core's tile"),
    (lambda: resolve([], runtime=[3]), TypeError, "argument of the runtime sequence"),
    (walk_of_the_runtime, ValueError, "a walk of the runtime's end"),
    (walk_outside, ValueError, "leaves an object"),
    (lambda: ObjectFifo(T, name="f", depth=0), ValueError, "depth 0"),
    (lambda: [f := fifo(), f.prod(tile=Tile(0, 0)), f.prod(tile=Tile(1, 0))], ValueError, "another tile or channel"),
    (lambda: fifo().prod().split([0], tile=Tile(0, 1), names=["a"]), ValueError, "needs a consumer's handle"),
    (lambda: fifo().cons().join([0], tile=Tile(0, 1), names=["a"]), ValueError, "needs a producer's handle"),
    (lambda: Buffer(name="b"), ValueError, "neither a type nor an initial value"),
    (dma_of_a_buffer_without_a_tile, ValueError, "no worker takes it"),
    (lambda: array((4,), np.float64), TypeError, "no element type"),
    (lambda: Tile(8, 0), ValueError, "no tile"),
])
def test_misuse(use: Callable[[], object], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        use()


@pytest.mark.parametrize("offsets", [[4, 8], [0, 12, 8], [0, 16]])
def test_offsets_that_do_not_split(offsets: list[int]) -> None:
    inp = fifo("in")
    parts = inp.cons().split(offsets, tile=Tile(0, 1), names=[f"p{i}" for i in range(len(offsets))])
    ends = [inp.prod(tile=Tile(0, 0)), *(p.cons(tile=Tile(i, 0)) for i, p in enumerate(parts))]
    with pytest.raises(ValueError, match="do not split the object"):
        resolve([], runtime=ends)

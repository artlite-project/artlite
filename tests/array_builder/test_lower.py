"""``array.lower``: the split stage's pools, ends and routes to buffers, locks, DMA channels and chains of BDs (host
only, hand-made designs)."""

from typing import Any

import pytest

from artlite.array import lower
from artlite.array import model as M

SHIM, MEM, CORE = (0, 0), (0, 1), (0, 2)


def pool(name: str, tile: M.Tile, *, elements: int = 8, depth: int = 2, parts: list[int] | None = None,
         dtype: str = "i32", **kw: Any) -> M.Pool:
    """A pool of ``depth`` objects, cut into segments of ``parts`` elements."""
    segments, at = [], 0
    for i, size in enumerate(parts or [elements]):
        segments.append(M.Segment(f"s{i}", at, size))
        at += size
    return M.Pool(name, tile, M.MemType((at,), dtype), depth, name, segments, **kw)


def end(name: str, role: str, p: M.Pool, **kw: Any) -> M.DmaEnd:
    return M.DmaEnd(name, p.tile, role, p.name, p.fifo, **kw)


def lowered(**fields: Any) -> M.Device:
    tiles = {x.tile for key in ("pools", "dma_ends", "core_ends", "route_ends", "buffers", "locks", "cores", "chains")
             for x in fields.get(key, ())}
    fields.setdefault("tiles", sorted(tiles))
    return lower.lower(M.Module([M.Device("main", **fields)])).devices[0]


def lock_map(d: M.Device) -> dict[str, M.Lock]:
    return {k.name: k for k in d.locks}


@pytest.mark.parametrize("role", ["fill", "drain"])
def test_pool_to_locks_and_chain(role: str) -> None:
    p = pool("p__pool", MEM, depth=3)
    d = lowered(pools=[p], dma_ends=[end("e", role, p)])
    assert [(b.name, b.type.elements) for b in d.buffers] == [(f"p__buf{i}", 8) for i in range(3)]
    assert [(k.name, k.init, k.id) for k in d.locks] == [("p__free0", 3, 0), ("p__filled0", 0, 1)]
    (chain,) = d.chains
    take, give = ("p__free0", "p__filled0") if role == "fill" else ("p__filled0", "p__free0")
    assert (chain.tile, chain.dir, chain.channel, chain.repeat) == (MEM, "S2MM" if role == "fill" else "MM2S", 0, 0)
    assert [(bd.buffer, bd.next, bd.id) for bd in chain.bds] == [("p__buf0", 1, 0), ("p__buf1", 2, 1),
                                                                 ("p__buf2", 0, 2)]
    assert all(bd.acquire == (take, 1, True) and bd.release == (give, 1) for bd in chain.bds)


def test_join_segments_fill_and_drain_on_their_own() -> None:
    """Each source of a join takes and gives the locks of its segment only, at its segment's offset."""
    p = pool("p__pool", MEM, parts=[4, 6])
    d = lowered(pools=[p], dma_ends=[end("a", "fill", p, segments=["s0"]), end("b", "fill", p, segments=["s1"])])
    a, b = d.chains
    assert [(bd.offset, bd.length) for bd in a.bds] == [(0, 4)] * 2
    assert [(bd.offset, bd.length) for bd in b.bds] == [(4, 6)] * 2
    assert {(bd.acquire[0], bd.release[0]) for bd in a.bds if bd.acquire and bd.release} == {
        ("p__free0", "p__filled0")}
    assert {(bd.acquire[0], bd.release[0]) for bd in b.bds if bd.acquire and bd.release} == {
        ("p__free1", "p__filled1")}
    assert a.channel != b.channel and not {bd.id for bd in a.bds} & {bd.id for bd in b.bds}


def test_one_end_walks_all_segments_object_by_object() -> None:
    p = pool("p__pool", MEM, parts=[4, 6])
    (chain,) = lowered(pools=[p], dma_ends=[end("e", "drain", p)]).chains
    assert [(bd.buffer, bd.offset) for bd in chain.bds] == [("p__buf0", 0), ("p__buf0", 4), ("p__buf1", 0),
                                                            ("p__buf1", 4)]
    assert [bd.next for bd in chain.bds] == [1, 2, 3, 0]


@pytest.mark.parametrize("depth", [1, 2])
def test_repeat(depth: int) -> None:
    """An object read three times: the fill waits for three free tokens and gives three filled ones, each read takes and
    gives one. One object repeats in the channel's repeat count, several in a BD per read."""
    p = pool("p__pool", MEM, depth=depth, repeat=3)
    d = lowered(pools=[p], dma_ends=[end("in", "fill", p), end("out", "drain", p)])
    assert lock_map(d)["p__free0"].init == 3 * depth
    chains = {c.dir: c for c in d.chains}
    fill, drain = chains["S2MM"], chains["MM2S"]
    assert all(bd.acquire == ("p__free0", 3, True) and bd.release == ("p__filled0", 3) for bd in fill.bds)
    assert all(bd.acquire == ("p__filled0", 1, True) and bd.release == ("p__free0", 1) for bd in drain.bds)
    assert len(fill.bds) == depth and fill.repeat == 0
    if depth == 1:
        assert len(drain.bds) == 1 and drain.repeat == 2
    else:
        assert [bd.buffer for bd in drain.bds] == ["p__buf0"] * 3 + ["p__buf1"] * 3 and drain.repeat == 0
        assert [bd.next for bd in drain.bds] == [1, 2, 3, 4, 5, 0]


def test_contiguous_pool_is_one_bd_that_steps_through_its_buffer() -> None:
    p = pool("p__pool", MEM, depth=4, contiguous=True)
    d = lowered(pools=[p], dma_ends=[end("e", "drain", p)])
    assert [b.type.elements for b in d.buffers] == [32]
    (bd,) = d.chains[0].bds
    assert (bd.length, bd.iteration, bd.next) == (8, (4, 8, 0), 0)


@pytest.mark.parametrize(("walk", "expected"), [
    ([(2, 4), (4, 1)], None),  # (one run of memory)
    ([(1, 9), (8, 1)], None),
    ([(4, 1), (2, 4)], [(4, 1), (2, 4)]),
    ([(1, 9), (4, 1), (1, 3), (2, 4)], [(4, 1), (2, 4)]),
])
def test_walk_is_normalized(walk: list[tuple[int, int]], expected: list[tuple[int, int]] | None) -> None:
    p = pool("p__pool", MEM)
    (chain,) = lowered(pools=[p], dma_ends=[end("e", "drain", p, walks=[walk])]).chains
    assert [bd.walk for bd in chain.bds] == [expected] * 2


def test_padding_lengthens_the_stream() -> None:
    p = pool("p__pool", MEM)
    e = end("e", "drain", p, walks=[[(2, 4), (4, 1)]], pads=[[(1, 1), (0, 2)]])
    (chain,) = lowered(pools=[p], dma_ends=[e]).chains
    assert [(bd.length, bd.walk) for bd in chain.bds] == [((2 + 2) * (4 + 2), [(2, 4), (4, 1)])] * 2


def test_streams_and_packet_headers() -> None:
    """A broadcast is a flow per destination; a packet route gives its sending BDs and tasks the header."""
    src = pool("src__pool", MEM)
    a, b = pool("a__pool", (0, 3)), pool("b__pool", (0, 4))
    out = pool("out__pool", (1, 1))
    bd = M.SeqBd(0, None, M.MemType((8,), "i32"), 0, 8)
    d = lowered(pools=[src, a, b, out],
                dma_ends=[end("s", "drain", src), end("a", "fill", a), end("b", "fill", b), end("o", "fill", out)],
                route_ends=[M.RouteEnd("host", SHIM)],
                routes=[M.Route("s", ["a", "b"]), M.Route("host", ["o"], packet=5)],
                sequences=[M.Sequence("sequence", [bd.type], [M.Configure(0, "host", [bd])])])
    at = {c.tile: (c.tile, "DMA", c.channel) for c in d.chains}
    assert [(f.source, f.dest) for f in d.flows] == [(at[MEM], at[(0, 3)]), (at[MEM], at[(0, 4)])]
    (packet,) = [p for p in d.packet_flows if p.id == 5]
    assert packet.source == (SHIM, "DMA", 0) and packet.dests == [at[(1, 1)]]
    assert [x.packet for x in d.sequences[0].body[0].bds] == [(0, 5)]
    assert all(x.packet is None for c in d.chains for x in c.bds)  # (only the sending end names it)
    assert [(t.name, t.dir, t.channel) for t in d.task_ends] == [("host", "MM2S", 0)]


def test_task_complete_tokens() -> None:
    """The tokens of a shim tile and of a memory tile with an awaited task go to the column's shim."""
    mt = M.MemType((8,), "i32")
    tasks = [M.Configure(0, "mem", [M.SeqBd(None, "buf", mt, 0, 8)], token=True)]
    d = lowered(tiles=[SHIM, MEM], buffers=[M.Buffer("buf", MEM, mt)], route_ends=[M.RouteEnd("mem", MEM)],
                sequences=[M.Sequence("sequence", [], tasks)])
    assert [(p.id, p.source, p.dests, p.keep_header) for p in d.packet_flows] == [
        (lower.SHIM_CONTROLLER, (SHIM, "TileControl", 0), [(SHIM, "South", 0)], True),
        (lower.MEM_CONTROLLER, (MEM, "TileControl", 0), [(SHIM, "South", 0)], True)]


def test_most_bds_first_on_the_half_with_room() -> None:
    """A memory tile's even and odd channels have 24 BD ids each: in the order of declaration, 12 + 12 + 24 BDs would
    not fit."""
    pools = [pool(f"{n}__pool", MEM, elements=1, depth=k) for n, k in (("a", 12), ("b", 12), ("c", 24))]
    d = lowered(pools=pools, dma_ends=[end(p.name[0], "fill", p) for p in pools])
    chains = {c.bds[0].buffer[0]: c for c in d.chains}
    assert chains["c"].channel % 2 == 0 and chains["a"].channel % 2 == chains["b"].channel % 2 == 1
    for c in d.chains:
        assert {bd.id for bd in c.bds} <= set(lower.bd_ids(MEM, int(c.channel)))
    ids = [bd.id for c in d.chains for bd in c.bds]
    assert len(set(ids)) == len(ids) == 48


def test_both_directions_share_the_bd_ids() -> None:
    pools = [pool(f"{n}__pool", MEM, elements=1, depth=16) for n in "ab"]
    d = lowered(pools=pools, dma_ends=[end("a", "fill", pools[0]), end("b", "drain", pools[1])])
    a, b = d.chains
    assert (a.dir, b.dir) == ("S2MM", "MM2S") and int(a.channel) % 2 != int(b.channel) % 2
    assert not {bd.id for bd in a.bds} & {bd.id for bd in b.bds}


def test_pinned_channel_is_kept_and_avoided() -> None:
    a, b = pool("a__pool", CORE), pool("b__pool", CORE)
    d = lowered(pools=[a, b], dma_ends=[end("a", "fill", a), end("b", "fill", b, channel=0)])
    assert {c.bds[0].buffer: c.channel for c in d.chains} == {"a__buf0": 1, "b__buf0": 0}


def test_packet_routes_share_a_pinned_channel() -> None:
    mt = M.MemType((8,), "i32")
    a, b = pool("a__pool", CORE), pool("b__pool", (0, 3))
    tasks = [M.Configure(i, n, [M.SeqBd(0, None, mt, 0, 8)]) for i, n in enumerate("xy")]
    d = lowered(pools=[a, b], dma_ends=[end("a", "fill", a), end("b", "fill", b)],
                route_ends=[M.RouteEnd("x", SHIM, 1), M.RouteEnd("y", SHIM, 1)],
                routes=[M.Route("x", ["a"], packet=1), M.Route("y", ["b"], packet=2)],
                sequences=[M.Sequence("sequence", [mt], tasks)])
    assert [t.channel for t in d.task_ends] == [1, 1]


def test_design_chains_locks_and_bd_ids_stay() -> None:
    """What a design numbers itself keeps its number; the rest takes what is free."""
    buf = M.Buffer("buf", CORE, M.MemType((8,), "i32"))
    chain = M.Chain(CORE, "S2MM", 0, [M.Bd("buf", 0, 8, acquire=("own", 1, True), next=0, id=0)])
    p = pool("p__pool", CORE)
    d = lowered(buffers=[buf], locks=[M.Lock("own", CORE, 1, 0), M.Lock("late", CORE)], chains=[chain], pools=[p],
                dma_ends=[end("e", "drain", p)])
    assert {k.name: k.id for k in d.locks} == {"own": 0, "late": 3, "p__free0": 1, "p__filled0": 2}
    assert [bd.id for c in d.chains for bd in c.bds] == [0, 1, 2]


def test_core_end_locks_by_role() -> None:
    p = pool("p__pool", CORE)
    d = lowered(pools=[p], core_ends=[M.CoreEnd("w", CORE, "fill", p.name), M.CoreEnd("r", CORE, "drain", p.name)])
    w, r = d.ports
    assert (w.acquire, w.release) == (r.release, r.acquire) == ("p__free0", "p__filled0")
    assert w.buffers == r.buffers == ["p__buf0", "p__buf1"]


def test_input_is_left_as_it_is() -> None:
    p = pool("p__pool", MEM)
    module = M.Module([M.Device("main", tiles=[MEM], pools=[p], dma_ends=[end("e", "drain", p)],
                                chains=[M.Chain(MEM, "S2MM", 1, [M.Bd("b", 0, 8, [(1, 3), (8, 1)])])])])
    before = M.dumps(module)
    lower.lower(module)
    assert M.dumps(module) == before


# --- errors -----------------------------------------------------------------------------------------------------------


def _fills(tile: M.Tile, *depths: int, channels: tuple[int | None, ...] = ()) -> dict[str, list[Any]]:
    pools = [pool(f"p{i}__pool", tile, elements=1, depth=n) for i, n in enumerate(depths)]
    pins = [*channels, *[None] * len(pools)]
    return {"pools": pools, "dma_ends": [end(f"e{i}", "fill", p, channel=pins[i]) for i, p in enumerate(pools)]}


def _own(tile: M.Tile, channel: int, *ids: int) -> M.Chain:
    """A chain the design writes itself, its BDs with ``ids``."""
    return M.Chain(tile, "S2MM", channel, [M.Bd("b", 0, 1, id=i) for i in ids or (None,)])


@pytest.mark.parametrize(("design", "error", "match"), [
    (_fills(CORE, 1, 1, 1), ValueError, r"\(0, 2\) is out of S2MM channels"),
    (_fills(MEM, *[1] * 7), ValueError, "out of S2MM channels"),
    (_fills(CORE, 1, channels=(2,)), ValueError, "channel 2 of tile .* is taken or missing"),
    (_fills(CORE, 1, 1, channels=(0, 0)), ValueError, "channel 0 of tile .* is taken or missing"),
    (_fills(CORE, 17), ValueError, "out of BD ids for channel"),
    (_fills(MEM, 25), ValueError, "out of BD ids for channel"),
    ({"chains": [M.Chain(CORE, "S2MM", 0, [M.Bd("b", 0, 1) for _ in range(17)])]}, ValueError, "out of BD ids"),
    ({**_fills(CORE, 1), "tiles": [MEM]}, ValueError, "does not declare"),
    ({"pools": [M.Pool("p", CORE, M.MemType((4,), "i32"), 1, "p", [M.Segment("s0", 0, 4, produce="x")])]},
     NotImplementedError, "one lock of its own"),
    ({"chains": [_own(CORE, 0), _own(CORE, 0)]}, ValueError, "two chains on S2MM 0"),
    ({**_fills(MEM, 1, channels=(1,)), "chains": [_own(MEM, 1)]}, ValueError, "two chains on S2MM 1"),
    ({"chains": [_own(MEM, 1, 3)]}, ValueError, "BD 3 of S2MM 1 is taken or out of its reach"),
    ({"chains": [_own(MEM, 0, 5, 5)]}, ValueError, "BD 5 of S2MM 0 is taken or out of its reach"),
])
def test_refused(design: dict[str, list[Any]], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        lowered(**design)


@pytest.mark.parametrize(("end_kw", "role", "error", "match"), [
    ({"walks": [[(8, 1)]], "pads": [[(1, 1)]]}, "fill", NotImplementedError, "padding without a walk, or on the fill"),
    ({"pads": [[(1, 1)]]}, "drain", NotImplementedError, "padding without a walk"),
    ({"walks": [[(3, 1)]]}, "drain", ValueError, "8 elements with the walk"),
])
def test_refused_walk(end_kw: dict[str, Any], role: str, error: type[Exception], match: str) -> None:
    p = pool("p__pool", MEM)
    with pytest.raises(error, match=match):
        lowered(pools=[p], dma_ends=[end("e", role, p, **end_kw)])


def test_refused_repeat_of_a_contiguous_pool() -> None:
    """Its one descriptor moves on at every run: it cannot read an object twice."""
    p = pool("p__pool", MEM, contiguous=True, repeat=2)
    with pytest.raises(NotImplementedError, match="segments or repeats"):
        lowered(pools=[p], dma_ends=[end("e", "drain", p)])


@pytest.mark.parametrize("kw", [{"parts": [4, 4]}, {"repeat": 2}, {"contiguous": True}])
def test_refused_core_end(kw: dict[str, Any]) -> None:
    p = pool("p__pool", CORE, **kw)
    with pytest.raises(NotImplementedError, match="a core end of a segmented, repeating or contiguous pool"):
        lowered(pools=[p], core_ends=[M.CoreEnd("c", CORE, "drain", p.name)])


@pytest.mark.parametrize("locks", [
    [M.Lock(f"k{i}", CORE) for i in range(17)],
    [M.Lock(f"k{i}", MEM) for i in range(65)],
    [M.Lock("a", CORE, 1, 3), M.Lock("b", CORE, 0, 3)],
    [M.Lock("a", MEM, 64)],
], ids=["core-17", "memtile-65", "same-id", "value-64"])
def test_refused_locks(locks: list[M.Lock]) -> None:
    with pytest.raises((ValueError, NotImplementedError), match="lock"):
        lowered(locks=locks)


# --- scratchpad parameters --------------------------------------------------------------------------------------------


def _with_params(bds: list[M.SeqBd], *names: str, body: list[M.Statement] | None = None,
                 extra: list[M.Op] | None = None, repeat: int = 0) -> M.Module:
    ops: list[M.Op] = [M.Configure(0, "host", bds, repeat=repeat), *(extra or [M.Start(0)])]
    device = M.Device("main", tiles=[SHIM, CORE], route_ends=[M.RouteEnd("host", SHIM)],
                      cores=[M.Core(CORE, body or [])],
                      sequences=[M.Sequence("sequence", [M.MemType((64,), "i32")], ops)])
    return M.Module([device], [M.Param(n) for n in names])


def test_core_parameter_waits_for_the_sequence() -> None:
    """The core reads a buffer of its own behind a lock the sequence sets once it has written the buffer."""
    m = lower.lower(_with_params([], "n", body=[M.ReadParam("%1", "n")], extra=[M.SyncParams()]))
    (d,) = m.devices
    (core,), (lock,), (buf,) = d.cores, d.locks, d.buffers
    assert core.body == [M.UseLock(lock.name, "acquire_eq", 1), M.Let("%1_word", "load", ["@" + buf.name, 0]),
                         M.Let("%1", "shr", ["%1_word", 2])]
    assert d.sequences[0].body[1:] == [M.CreateScratchpad(4), M.WriteBuffer(buf.name, 0, 0),
                                       M.AddFromScratchpad(buf.name, 0, 0), M.SetLock(lock.name, 1)]


def _shim_bd(*, elements: int = 64, length: int = 16, dtype: str = "i32", **kw: Any) -> M.SeqBd:
    return M.SeqBd(0, None, M.MemType((elements,), dtype), 0, length, **kw)


def _rows(elements: int, **kw: Any) -> M.SeqBd:
    """Rows of 8, 16 apart."""
    return _shim_bd(elements=elements, sizes=[1, 1, 4, 8], strides=[0, 0, 16, 1], **kw)


@pytest.mark.parametrize(("bd", "bounds"), [
    (_shim_bd(offset_param="a"), (0, 48, None)),
    (_shim_bd(dtype="bf16", offset_param="a"), (0, 48, 2)),
    (_rows(64, offset_param="a"), (0, 8, None)),
    (_shim_bd(length=0, length_param="a", length_unit=16), (0, 4, None)),
    (_rows(56, length=0, length_param="a", length_unit=8), (0, 4, None)),
    (_rows(55, length=0, length_param="a", length_unit=8), (0, 3, None)),
], ids=["offset", "half-words", "strided-offset", "length", "rows-fit", "rows-one-short"])
def test_parameter_bounds_keep_the_bd_in_its_buffer(bd: M.SeqBd, bounds: tuple[int, int, int | None]) -> None:
    (p,) = lower.lower(_with_params([bd], "a")).params
    assert (p.min, p.max, p.multiple) == bounds and p.index == 0


@pytest.mark.parametrize("unit", [4, 12])
def test_refused_length_unit_that_is_no_whole_row(unit: int) -> None:
    with pytest.raises(ValueError, match="no whole steps of the 8"):
        lower.lower(_with_params([_rows(64, length=0, length_param="a", length_unit=unit)], "a"))


def test_offset_and_length_parameters_bound_each_other() -> None:
    bd = _shim_bd(length=0, offset_param="at", length_param="n", length_unit=16)
    at, n = lower.lower(_with_params([bd], "at", "n")).params
    assert (at.kind, n.kind, n.joint) == ("addr", "addr", [("at", 16, 64)])


def test_repeat_parameter_and_unused_parameter() -> None:
    m = _with_params([_shim_bd()], "spare", "r", extra=[M.Start(0, "r")], repeat=3)
    spare, r = lower.lower(m).params
    assert (spare.kind, spare.index) == ("core", None)
    assert (r.kind, r.index, r.min, r.max) == ("repeat", 0, 0, 3)


@pytest.mark.parametrize(("module", "match"), [
    (_with_params([_shim_bd(offset_param="a")], "a", body=[M.ReadParam("%1", "a")]), "both a BD's offset and read"),
    (_with_params([], "a", body=[M.ReadParam("%1", "a")], extra=[M.SyncParams()] * 2), "synchronized twice"),
    (_with_params([], extra=[M.SyncParams()]), "without parameters"),
], ids=["offset-and-core", "synced-twice", "synced-without"])
def test_refused_parameters(module: M.Module, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        lower.lower(module)

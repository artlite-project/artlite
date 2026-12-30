"""``array.route``: the stream switches' configuration of circuit and packet flows, what ``verify`` rejects of a
configuration, and the flows with no configuration (host only)."""

from collections.abc import Callable

import pytest

from artlite.array import model as M
from artlite.array import route

SHIM, MEM = (0, 0), (0, 1)


def dma(tile: M.Tile, channel: int = 0) -> M.Channel:
    return tile, "DMA", channel


def routed(flows: list[M.Flow] | None = None, packet_flows: list[M.PacketFlow] | None = None, *,
           shared_receivers: bool = False) -> M.Device:
    """A device of these flows on the tiles of their ends, routed."""
    flows, packet_flows = flows or [], packet_flows or []
    ends = [x for f in flows for x in (f.source, f.dest)] + [x for p in packet_flows for x in (p.source, *p.dests)]
    d = M.Device("main", tiles=sorted({tile for tile, _, _ in ends}), flows=flows, packet_flows=packet_flows,
                 shared_receivers=shared_receivers)
    route.route(d)
    return d


def box(d: M.Device, tile: M.Tile, *, mux: bool = False) -> M.Switchbox:
    (found,) = [s for s in d.switchboxes if s.tile == tile and s.mux == mux]
    return found


@pytest.mark.parametrize(("source", "dest", "hops"), [
    (dma(SHIM), dma((1, 3)), 4),
    (dma((0, 5), 1), dma(SHIM, 1), 5),
    (dma(MEM, 5), ((3, 2), "Core", 0), 4),
])
def test_circuit_takes_a_shortest_path(source: M.Channel, dest: M.Channel, hops: int) -> None:
    d = routed([M.Flow(source, dest)])
    assert route.verify(d) == (hops, hops)
    assert {s.tile for s in d.switchboxes} <= set(d.tiles)  # (the tiles it passes join the device)
    assert [s.tile for s in d.switchboxes if s.mux] == [t for t, _, _ in (source, dest) if t == SHIM]


def test_broadcast_forks_late() -> None:
    d = routed([M.Flow(dma(MEM), dma((0, 2))), M.Flow(dma(MEM), dma((0, 3)))])
    assert route.verify(d) == (2, 2)  # (one link per hop, not one per destination)
    fork = box(d, (0, 2)).connects
    assert len(fork) == 2 and len({c[:2] for c in fork}) == 1


def test_packet_ids_share_links() -> None:
    d = routed(packet_flows=[M.PacketFlow(1, dma(MEM), [dma((0, 3))]), M.PacketFlow(2, dma(MEM), [dma((0, 4))])])
    assert route.verify(d) == (5, 3)  # (2 and 3 hops, the first two shared)
    ((port, channel, rules),) = box(d, MEM).rules
    assert (port, channel) == ("DMA", 0) and [r[:2] for r in rules] == [(31, 1), (31, 2)]
    passed = box(d, (0, 2))  # (both ids go on by one link: no arbiter)
    assert len(passed.connects) == 1 and not passed.masters and not passed.rules


def test_streams_in_transit_take_no_arbiter() -> None:
    """Shared x streams of columns 0 .. 3 (each for its column and the fourth one on) beside each column's own stream: the
    shims between pass them by circuit connections, and an id that ends or starts at a shim takes an arbiter."""
    d = routed(packet_flows=[M.PacketFlow(6, dma((c, 0)), [dma((c, 1))]) for c in range(8)]
               + [M.PacketFlow(10 + c, dma((c, 0)), [dma((c, 1)), dma((c + 4, 1))]) for c in range(4)],
               shared_receivers=True)
    route.verify(d)
    shims = [box(d, (c, 0)) for c in range(8)]
    assert [sum(p == "West" for p, *_ in s.connects) for s in shims] == [0, 1, 2, 3, 4, 3, 2, 1]
    assert max(a for s in shims for *_, amsels, _ in s.masters for a, _ in amsels) <= 1


def test_a_link_with_two_ways_is_packet_switched() -> None:
    """Ids that part at a switch, and a link that a second slave port feeds, go through arbiters."""
    d = routed(packet_flows=[M.PacketFlow(1, dma(MEM), [dma((0, 3))]), M.PacketFlow(2, dma(MEM), [dma((1, 2))])])
    route.verify(d)
    at = box(d, (0, 2))
    assert not at.connects and len(at.rules[0][2]) == 2


def test_verify_refuses_packets_that_end_in_a_circuit_port() -> None:
    d = routed(packet_flows=[M.PacketFlow(1, dma(MEM), [dma((0, 2))])])
    end = box(d, (0, 2))
    ((port, channel, _),) = end.rules
    end.connects, end.masters, end.rules = [(port, channel, "DMA", 0)], [], []
    with pytest.raises(route.RouteError, match="end in the circuit port"):
        route.verify(d)


@pytest.mark.parametrize(("ids", "slots"), [((4, 5, 6, 7), 1), ((3, 4), 2), ((1, 2, 4, 8), 4)])
def test_ids_of_one_way_share_rules_that_match_no_other(ids: tuple[int, ...], slots: int) -> None:
    d = routed(packet_flows=[M.PacketFlow(i, dma(MEM), [dma((0, 2))]) for i in ids])
    route.verify(d)
    ((_, _, rules),) = box(d, MEM).rules
    assert len(rules) == slots
    assert {i for i in range(32) for mask, value, _, _ in rules if i & mask == value} == set(ids)


def cut(n: int) -> list[M.Flow]:
    """``n`` streams from columns 0 and 1 to columns 6 and 7 (20 links lead from column 1 to column 2)."""
    sources, dests = ([dma((c, 1), k) for c in cols for k in range(6)]
                      + [dma((c, r), k) for c in cols for r in range(2, 6) for k in (0, 1)] for cols in ((0, 1), (6, 7)))
    return [M.Flow(s, t) for s, t in zip(sources[:n], dests[:n], strict=True)]


def test_congested_cut_is_negotiated() -> None:
    d = routed(cut(20))
    route.verify(d)
    east = [c for s in d.switchboxes if s.tile[0] == 1 for c in s.connects if c[2] == "East"]
    assert len(east) == 20  # (every link carries one stream)


def test_equal_flows_get_their_own_switchboxes() -> None:
    flows = [M.Flow(dma(MEM, 3), dma((0, 4), 1))]
    first = routed(list(flows))
    first.switchboxes[0].connects.clear()
    route.verify(routed(list(flows)))


# --- what verify rejects ----------------------------------------------------------------------------------------------


def _circuit() -> M.Device:
    return routed([M.Flow(dma(SHIM), dma((0, 3)))])


def _packets() -> M.Device:
    """Two packet streams from the memory tile, one to each of two tiles."""
    return routed(packet_flows=[M.PacketFlow(1, dma(MEM), [dma((0, 3))]), M.PacketFlow(2, dma(MEM), [dma((0, 4))])])


def _two_sources() -> M.Device:
    """Packet streams of two tiles into the two DMA channels of a third."""
    return routed(packet_flows=[M.PacketFlow(1, dma(MEM), [dma((0, 3))]),
                                M.PacketFlow(2, dma((0, 2)), [dma((0, 3), 1)])])


def _drop_connect(d: M.Device) -> None:
    box(d, (0, 2)).connects = []


def _drop_switchbox(d: M.Device) -> None:
    d.switchboxes = [s for s in d.switchboxes if s.tile != (0, 2)]


def _second_destination(d: M.Device) -> None:
    ((port, channel, _, _),) = box(d, (0, 3)).connects
    box(d, (0, 3)).connects.append((port, channel, "DMA", 1))


def _master_fed_twice(d: M.Device) -> None:
    box(d, (0, 3)).connects *= 2


def _missing_connection(d: M.Device) -> None:
    ((port, channel, _, _),) = box(d, (0, 3)).connects
    box(d, (0, 3)).connects = [(port, channel, "Core", 1)]


def _idle_connection(d: M.Device) -> None:
    box(d, (0, 2)).connects.append(("North", 0, "East", 0))


def _no_shim_mux(d: M.Device) -> None:
    box(d, SHIM, mux=True).connects = []


def _undeclared_tile(d: M.Device) -> None:
    d.tiles.remove((0, 2))


def _rules(d: M.Device, tile: M.Tile, change: Callable[[int, int, int, int], tuple[int, int, int, int]]) -> None:
    """The rules of ``tile``'s first slave port with its first one changed."""
    s = box(d, tile)
    port, channel, rules = s.rules[0]
    s.rules = [(port, channel, [change(*rules[0]), *rules[1:]]), *s.rules[1:]]


def _wrong_rule_value(d: M.Device) -> None:
    _rules(d, (0, 3), lambda mask, _, arbiter, msel: (mask, 9, arbiter, msel))


def _wrong_rule_mask(d: M.Device) -> None:
    _rules(d, (0, 3), lambda _, __, arbiter, msel: (0, 0, arbiter, msel))  # (takes every id)


def _idle_arbiter(d: M.Device) -> None:
    _rules(d, (0, 3), lambda mask, value, _, __: (mask, value, 5, 3))


def _header_kept(d: M.Device) -> None:
    s = box(d, (0, 4))
    s.masters = [(port, channel, amsels, True) for port, channel, amsels, _ in s.masters]


def _one_arbiter_for_both(d: M.Device) -> None:
    s = box(d, (0, 3))
    s.masters = [("DMA", 0, [(0, 0)], False), ("DMA", 1, [(0, 1)], False)]
    into = {value: (port, channel) for port, channel, [(_, value, _, _)] in s.rules}
    s.rules = [(*into[1], [(31, 1, 0, 0)]), (*into[2], [(31, 2, 0, 1)])]


@pytest.mark.parametrize(("make", "corrupt", "match"), [
    (_circuit, _drop_connect, "stalls"),
    (_circuit, _drop_switchbox, "the switch is not configured"),
    (_circuit, _second_destination, r"reaches .*\(\(0, 3\), 'DMA', 1\)"),
    (_circuit, _master_fed_twice, "fed twice"),
    (_circuit, _missing_connection, "no connection"),
    (_circuit, _idle_connection, "no flow goes through the connect"),
    (_circuit, _no_shim_mux, "the shim mux does not take DMA 0"),
    (_circuit, _undeclared_tile, "not a tile of the device"),
    (_packets, _wrong_rule_value, "no rule of .* takes packet 1"),
    (_packets, _wrong_rule_mask, "reaches"),
    (_packets, _idle_arbiter, "no master takes arbiter 5 msel 3"),
    (_packets, _header_kept, "header kept = True"),
    (_two_sources, _one_arbiter_for_both, "arbiter 0 is shared by independent streams"),
])
def test_verify_rejects(make: Callable[[], M.Device], corrupt: Callable[[M.Device], None], match: str) -> None:
    d = make()
    route.verify(d)
    corrupt(d)
    with pytest.raises(route.RouteError, match=match):
        route.verify(d)


# --- flows with no configuration --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("flows", "packet_flows", "error", "match"), [
    ([M.Flow(dma(MEM, 0), dma((0, 2))), M.Flow(dma(MEM, 1), dma((0, 2)))], [], route.RouteError,
     "two circuit flows end at"),
    ([M.Flow(dma(MEM), dma((0, 2)))], [M.PacketFlow(1, dma(MEM), [dma((0, 3))])], route.RouteError,
     "both a circuit and a packet source"),
    ([], [M.PacketFlow(32, dma(MEM), [dma((0, 2))])], route.RouteError, "packet id 32"),
    ([], [M.PacketFlow(1, dma(MEM), [dma((0, 2))]), M.PacketFlow(1, dma(MEM), [dma((0, 3))], keep_header=True)],
     NotImplementedError, "differ in keep_header"),
    ([], [M.PacketFlow(i, dma(MEM), [dma((0, 2))]) for i in (1, 2, 4, 8, 16)], NotImplementedError,
     "take 5 rules"),  # (no two of these ids fit one rule)
    ([], [M.PacketFlow(1, dma((0, 2)), [dma(SHIM)])], NotImplementedError, "a packet flow to a shim DMA"),
    ([], [M.PacketFlow(1, dma(MEM), [((0, 2), "TileControl", 0)])], NotImplementedError, "a header dropped"),
    ([M.Flow(dma(MEM), dma(SHIM, 2))], [], NotImplementedError, "shim DMA destination channel"),
    ([M.Flow(dma(SHIM, 2), dma(MEM))], [], NotImplementedError, "shim DMA source channel"),
    ([M.Flow(dma(MEM, 6), dma((0, 2)))], [], NotImplementedError, "stream source"),
    ([M.Flow(dma(MEM), dma((0, 2), 2))], [], NotImplementedError, "stream destination"),
])
def test_refused(flows: list[M.Flow], packet_flows: list[M.PacketFlow], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        routed(flows, packet_flows)


def test_more_streams_than_links_have_no_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(route, "ROUNDS", 10)
    with pytest.raises(route.RouteError, match="no route within the switches' links and arbiters after 10 rounds"):
        routed(cut(24))

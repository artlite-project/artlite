"""Flows and packet flows -> the stream switches' configuration (``Device.switchboxes``), and its verifier.

The array is NPU2 (AIE2P): 8 columns of a shim tile (row 0), a memory tile (row 1) and four core tiles (rows 2-5).
``num_slaves`` / ``num_masters`` / ``legal`` are its switches' ports and connections.
A shim tile's DMA reaches its switch through the shim mux: MM2S channels 0 / 1 are South slaves 3 / 7, S2MM
channels 0 / 1 are South masters 2 / 3.

The router is a small negotiated-congestion (PathFinder) router, deterministic. A *net* is a circuit-switched source
channel with all its destinations, or a packet source channel with one id; its route is a tree grown destination by
destination (the nearest first), each branch a shortest path from any point of the tree. A link (a switch's master
port) holds one circuit net, or packet nets that may share it: nets of one source port, or nets whose ids differ and
that either end at the same channels or all end in tiles' control ports, which always drain (so a packet never holds
an arbiter waiting for another). In a design with ``shared_receivers`` also nets that end in the link, and nets where
one's destinations are among the other's: there a packet can wait behind another net's, so the design has to keep the
two from being under way together. A prioritized net shares with prioritized ones of its destinations only. Among
routes the router takes the fewest hops, then vertical over horizontal ones, then the emptiest links; unrelated packet
nets keep separate links where there are free ones. A switch with more packet streams to keep apart than arbiters
makes further packet links through it dearer, and its nets are routed again.

Packet switching at a tile: a link whose packets all go on by the same links, which nothing else enters, is a circuit
connection there (``_transit``: a packet's header passes it as data does), so streams on their way take no arbiter. Of
the others, master ports that one (slave port, id) reaches are tied to one arbiter; each tied group takes its own
arbiter, and each of its master sets an msel. A prioritized group takes arbiter 5, msel 3. The ids of a slave port that
take the same way share rules (``_cubes``), which match no other id: a port has 4 slots. A design that routes a stream
of its own at run time takes a slot and an arbiter that the configuration leaves (``decode.route``, ``moe.ctl``): a
packet that waits holds its arbiter, so on an arbiter in use that stream would wait for the design's.

The last field of a ``Switchbox``'s master is True at a destination of a flow that keeps the packet header and False
elsewhere, where ``keeps_header`` says what the configuration writes: kept unless the port is a DMA, or a shim's South.

``route`` leaves ``flows`` and ``packet_flows`` in place (``verify`` reads them) and appends the tiles it routes
through to ``device.tiles``. Each new set of flows it routes goes through ``verify``, which walks every stream and
also holds the sharing of arbiters that the link rule above does not see (a multicast ties two links to one).
"""

from __future__ import annotations

import functools
import heapq
from collections.abc import Hashable, Iterator
from typing import NamedTuple

from .model import PORTS, Channel, Connection, Device, Masters, Rules, Switchbox, Tile

COLUMNS, ROWS = 8, 6
ARBITERS, MSELS, SLOTS, ID_MASK = 6, 4, 4, 31
PRIORITY_AMSEL = (ARBITERS - 1, MSELS - 1)
ROUNDS = 100
DIRECTIONS = {"North": (0, 1, "South"), "South": (0, -1, "North"), "East": (1, 0, "West"), "West": (-1, 0, "East")}
SHIM_DMA_SLAVE = {0: 3, 1: 7}  # MM2S channel -> the shim switch's South slave port it enters by
SHIM_DMA_MASTER = {0: 2, 1: 3}  # S2MM channel -> the South master port that feeds it
SHIM_MUX = frozenset({*(("DMA", c, "North", p) for c, p in SHIM_DMA_SLAVE.items()),
                      *(("North", p, "DMA", c) for c, p in SHIM_DMA_MASTER.items())})

_SHIM_SLAVES = {"FIFO": 1, "South": 8, "West": 4, "North": 4, "East": 4, "Trace": 1, "TileControl": 1}
_SHIM_MASTERS = {"FIFO": 1, "South": 6, "West": 4, "North": 6, "East": 4, "TileControl": 1}
_MEM_SLAVES = {"DMA": 6, "South": 6, "North": 4, "Trace": 1, "TileControl": 1}
_MEM_MASTERS = {"DMA": 6, "South": 4, "North": 6, "TileControl": 1}
_CORE_SLAVES = {"Core": 1, "DMA": 2, "FIFO": 1, "South": 6, "West": 4, "North": 4, "East": 4, "Trace": 2,
                "TileControl": 1}
_CORE_MASTERS = {"Core": 1, "DMA": 2, "FIFO": 1, "South": 4, "West": 4, "North": 6, "East": 4, "TileControl": 1}


class RouteError(ValueError):
    """A configuration that does not do what the flows ask, or a set of flows with no route."""


class _Crowded(RouteError):
    """``tile``'s packet streams need more arbiters than its switch has."""

    def __init__(self, tile: Tile, streams: int) -> None:
        super().__init__(f"tile {tile}: {streams} packet streams to keep apart, more than the arbiters")
        self.tile = tile


# --- the hardware -----------------------------------------------------------------------------------------------------


def _ports(tile: Tile, table: tuple[dict[str, int], dict[str, int], dict[str, int]], bundle: str) -> int:
    col, row = tile
    if (bundle == "West" and col == 0) or (bundle == "East" and col == COLUMNS - 1):
        return 0
    if bundle == "North" and row == ROWS - 1:
        return 0
    return table[min(row, 2)].get(bundle, 0)


def num_slaves(tile: Tile, bundle: str) -> int:
    """The input ports of ``bundle`` of a tile's stream switch."""
    return _ports(tile, (_SHIM_SLAVES, _MEM_SLAVES, _CORE_SLAVES), bundle)


def num_masters(tile: Tile, bundle: str) -> int:
    """The output ports of ``bundle`` of a tile's stream switch."""
    return _ports(tile, (_SHIM_MASTERS, _MEM_MASTERS, _CORE_MASTERS), bundle)


def legal(tile: Tile, slave: tuple[str, int], master: tuple[str, int]) -> bool:
    """Whether a tile's switch connects a slave port to a master port (each its bundle and channel)."""
    (src, src_channel), (dst, dst_channel) = slave, master
    if not (0 <= src_channel < num_slaves(tile, src) and 0 <= dst_channel < num_masters(tile, dst)):
        return False
    row = tile[1]
    if row == 1:
        if src == "DMA":
            return src_channel == dst_channel if dst == "DMA" else dst in ("TileControl", "South", "North")
        if src == "TileControl":
            return dst_channel == 5 if dst == "DMA" else dst in ("South", "North")
        if src in ("South", "North"):
            if dst in ("DMA", "TileControl"):
                return True
            return dst in ("South", "North") and src_channel == dst_channel
        if src == "Trace":
            return dst_channel == 5 if dst == "DMA" else dst == "South"
        return False
    streams = ("TileControl", "FIFO", "South", "West", "North", "East")
    if row == 0:
        if src == "TileControl":
            return dst != "TileControl"
        if src in ("FIFO", "South"):
            return dst in streams
        if src in ("West", "North", "East"):
            return src_channel == dst_channel if src == dst else dst in streams
        if src == "Trace":
            return dst in ("FIFO", "South") or (dst in ("West", "East") and dst_channel == 0)
        return False
    if src in ("DMA", "FIFO", "South", "West", "North", "East"):
        return src_channel == dst_channel if src == dst else dst in ("Core", "DMA", *streams)
    if src == "Core":
        return dst != "Core"
    if src == "TileControl":
        return dst not in ("TileControl", "DMA")
    if src == "Trace":
        return dst_channel == 0 if dst == "DMA" else dst in ("FIFO", "South")
    return False


def neighbor(tile: Tile, bundle: str) -> Tile | None:
    """The tile a master port of a direction leads to (None: none; a shim's South leaves the array's switches)."""
    dc, dr, _ = DIRECTIONS[bundle]
    col, row = tile[0] + dc, tile[1] + dr
    return (col, row) if 0 <= col < COLUMNS and 0 <= row < ROWS else None


def keeps_header(tile: Tile, bundle: str, flag: bool) -> bool:
    """Whether a packet master port keeps the header: its flag, or it is on the way (no DMA, no shim's South)."""
    return flag or (bundle != "DMA" and (tile[1] != 0 or bundle != "South"))


# --- the routing graph ------------------------------------------------------------------------------------------------


class _Graph:
    """The slave ports (nodes) and master ports (resources) of the array, numbered once."""

    def __init__(self) -> None:
        tiles = [(c, r) for c in range(COLUMNS) for r in range(ROWS)]
        order = [p for p in PORTS if p not in ("PLIO", "NOC", "FIFO", "Trace")]
        self.slaves: list[tuple[Tile, str, int]] = [
            (t, b, k) for t in tiles for b in order for k in range(num_slaves(t, b))]
        self.masters: list[tuple[Tile, str, int]] = [
            (t, b, k) for t in tiles for b in order for k in range(num_masters(t, b))]
        self.slave_id = {s: i for i, s in enumerate(self.slaves)}
        self.master_id = {m: i for i, m in enumerate(self.masters)}
        self.edge: list[tuple[Tile, str]] = [(t, b) for t, b, _ in self.masters]
        self.horizontal = [b in ("West", "East") for _, b, _ in self.masters]
        # per master: the slave port it feeds, -1 where it ends at this tile
        self.feeds = []
        for t, b, k in self.masters:
            far = neighbor(t, b) if b in DIRECTIONS else None
            self.feeds.append(-1 if far is None else self.slave_id.get((far, DIRECTIONS[b][2], k), -1))
        by_tile: dict[Tile, list[int]] = {}
        for m, (t, _, _) in enumerate(self.masters):
            by_tile.setdefault(t, []).append(m)
        # per slave: the links (master, slave fed) it can go on to; turning back into the same side is left out
        self.links: list[list[tuple[int, int]]] = []
        for t, sb, sk in self.slaves:
            self.links.append([(m, self.feeds[m]) for m in by_tile[t] if self.feeds[m] >= 0
                               and self.masters[m][1] != sb and legal(t, (sb, sk), self.masters[m][1:])])


@functools.cache
def _graph() -> _Graph:
    return _Graph()


class _Net:
    """A source channel's tree: ``packet``: the id of a packet net, None of a circuit one; ``loose``: the design has
    ``shared_receivers``."""

    def __init__(self, *, source: Channel, packet: int | None, dests: tuple[Channel, ...], priority: bool = False,
                 keep: bool = False, loose: bool = False) -> None:
        self.source, self.packet, self.dests, self.priority, self.keep = source, packet, dests, priority, keep
        self.loose = loose
        self.dest_set = frozenset(dests)
        self.exits = {_graph().master_id[_exit(d)] for d in dests}
        self.drains = all(d[1] == "TileControl" for d in dests)
        self.tree: list[tuple[int, int]] = []  # (slave, master) connections

    def shares(self, other: _Net, link: int) -> bool:
        """Whether this net and ``other`` may both use the master port ``link``."""
        if self.packet is None or other.packet is None or self.priority != other.priority:
            return False
        if self.source == other.source:
            return True
        if self.packet == other.packet:
            return False
        if self.dest_set == other.dest_set:
            return True
        if self.priority:
            return False
        return (self.drains and other.drains) or (self.loose and (
            link in self.exits & other.exits or self.dest_set <= other.dest_set or self.dest_set >= other.dest_set))


def _entry(source: Channel) -> tuple[Tile, str, int]:
    """The switch's slave port a source channel enters by."""
    tile, port, channel = source
    if tile[1] == 0 and port == "DMA":
        if channel not in SHIM_DMA_SLAVE:
            raise NotImplementedError(f"shim DMA source channel {source}")
        return tile, "South", SHIM_DMA_SLAVE[channel]
    if port not in ("DMA", "Core", "TileControl") or not 0 <= channel < num_slaves(tile, port):
        raise NotImplementedError(f"stream source {source}")
    return source


def _exit(dest: Channel) -> tuple[Tile, str, int]:
    """The switch's master port a destination channel is fed by."""
    tile, port, channel = dest
    if tile[1] == 0 and port == "DMA":
        if channel not in SHIM_DMA_MASTER:
            raise NotImplementedError(f"shim DMA destination channel {dest}")
        return tile, "South", SHIM_DMA_MASTER[channel]
    ends = ("South",) if tile[1] == 0 else ("DMA", "Core")
    if port not in (*ends, "TileControl") or not 0 <= channel < num_masters(tile, port):
        raise NotImplementedError(f"stream destination {dest}")
    return dest


def _distance(a: Tile, b: Tile) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _nets(device: Device) -> list[_Net]:
    """The nets of a device's flows, prioritized ones first."""
    circuit: dict[Channel, list[Channel]] = {}
    taken: set[Channel] = set()
    for f in device.flows:
        if f.dest in taken:
            raise RouteError(f"two circuit flows end at {f.dest}")
        taken.add(f.dest)
        circuit.setdefault(f.source, []).append(f.dest)
    packet: dict[tuple[Channel, int], tuple[list[Channel], bool, bool]] = {}
    for p in device.packet_flows:
        if not 0 <= p.id <= ID_MASK:
            raise RouteError(f"packet id {p.id} of {p.source}")
        if p.source in circuit:
            raise RouteError(f"{p.source} is both a circuit and a packet source")
        dests, keep, priority = packet.setdefault((p.source, p.id), ([], p.keep_header, p.priority))
        if (keep, priority) != (p.keep_header, p.priority):
            raise NotImplementedError(f"packet flows {p.id} of {p.source} differ in keep_header or priority")
        dests.extend(d for d in p.dests if d not in dests)
    nets = []
    for (source, ident), (dests, keep, priority) in packet.items():
        for tile, port, channel in dests:
            if tile[1] == 0 and port == "DMA":
                raise NotImplementedError(f"a packet flow to a shim DMA: {(tile, port, channel)}")
            if not keep and keeps_header(tile, port, False):
                raise NotImplementedError(f"a header dropped at {(tile, port, channel)}")
        nets.append(_Net(source=source, packet=ident, dests=tuple(dests), priority=priority, keep=keep,
                         loose=device.shared_receivers))
    nets += [_Net(source=s, packet=None, dests=tuple(d)) for s, d in circuit.items()]
    nets.sort(key=lambda n: not n.priority)
    return nets


class _Router:
    """PathFinder: every net takes its cheapest tree; links two nets may not share grow dearer until none are."""

    def __init__(self, nets: list[_Net]) -> None:
        self.g = _graph()
        self.nets = nets
        self.users: dict[int, list[_Net]] = {}  # master -> the nets on it
        self.edge_load: dict[tuple[Tile, str], int] = {}
        self.history: dict[int, int] = {}
        self.pressure = 1.0
        self.crowded: dict[Tile, int] = {}  # -> how often its packet streams needed too many arbiters

    def run(self) -> list[Switchbox]:
        """The switches' configuration of a routing without clashes."""
        todo, why = self.nets, ""
        for _ in range(ROUNDS):
            for net in todo:
                self._remove(net)
                self._route(net)
            clashes = {m for m, users in self.users.items()
                       if any(not a.shares(b, m) for i, a in enumerate(users) for b in users[i + 1:])}
            if not clashes:
                try:
                    return _switchboxes(self.nets)
                except _Crowded as e:
                    self.crowded[e.tile] = self.crowded.get(e.tile, 0) + 1
                    todo = [n for n in self.nets
                            if n.packet is not None and any(self.g.masters[m][0] == e.tile for _, m in n.tree)]
                    why = str(e)
                    continue
            for m in clashes:
                self.history[m] = self.history.get(m, 0) + 1
            self.pressure *= 2
            todo = [n for n in self.nets if any(m in clashes for _, m in n.tree)]
            why = "still shared: " + ", ".join(str(self.g.masters[m]) for m in sorted(clashes)[:4])
        raise RouteError(f"no route within the switches' links and arbiters after {ROUNDS} rounds: {why}")

    def _remove(self, net: _Net) -> None:
        for _, m in net.tree:
            users = self.users[m]
            users.remove(net)
            if not users:
                del self.users[m]
                self.edge_load[self.g.edge[m]] -= 1
        net.tree = []

    def _cost(self, m: int, net: _Net) -> float:
        g = self.g
        users = self.users.get(m)
        cost = 1.001 if g.horizontal[m] else 1.0
        over = 0
        if users is not None:
            over = sum(not net.shares(u, m) for u in users)
            if not over:
                if all(u.source == net.source for u in users):
                    cost -= 0.001
                else:
                    cost += 0.01 if all(u.dest_set == net.dest_set for u in users) else 0.5
        else:
            cost += 0.0001 * self.edge_load.get(g.edge[m], 0)
            if net.packet is not None and self.crowded:
                cost += self.crowded.get(g.masters[m][0], 0)
        return cost * (1 + self.history.get(m, 0)) * (1 + self.pressure * over)

    def _route(self, net: _Net) -> None:
        g = self.g
        root = g.slave_id[_entry(net.source)]
        nodes = [root]  # the tree's slave ports, in the order they joined
        fed = {root}
        source_tile = net.source[0]
        for dest in sorted(net.dests, key=lambda d: (_distance(source_tile, d[0]), d)):
            end = _exit(dest)
            target = g.master_id[end]
            tile = end[0]
            came: dict[int, tuple[int, int]] = {}  # slave -> (slave before, master between)
            best = {s: 0.0 for s in nodes}
            heap = [(0.999 * _distance(g.slaves[s][0], tile), 0.0, s) for s in nodes]
            heapq.heapify(heap)
            last = None  # the slave port the target is reached from
            while heap:
                _, cost, s = heapq.heappop(heap)
                if s < 0:
                    last = ~s
                    break
                if cost > best[s]:
                    continue
                t, bundle, channel = g.slaves[s]
                if t == tile and legal(t, (bundle, channel), end[1:]):
                    total = cost + self._cost(target, net)
                    heapq.heappush(heap, (total, total, ~s))
                for m, nxt in g.links[s]:
                    if nxt in fed:
                        continue
                    total = cost + self._cost(m, net)
                    if total < best.get(nxt, float("inf")):
                        best[nxt] = total
                        came[nxt] = s, m
                        heapq.heappush(heap, (total + 0.999 * _distance(g.slaves[nxt][0], tile), total, nxt))
            if last is None:
                raise RouteError(f"no path from {net.source} to {dest}")
            branch = [(last, target)]
            while last not in fed:
                before, m = came[last]
                branch.append((before, m))
                nodes.append(last)
                fed.add(last)
                last = before
            for s, m in reversed(branch):
                net.tree.append((s, m))
                users = self.users.get(m)
                if users is None:
                    self.users[m] = [net]
                    self.edge_load[g.edge[m]] = self.edge_load.get(g.edge[m], 0) + 1
                elif net not in users:
                    users.append(net)


# --- switchboxes ------------------------------------------------------------------------------------------------------


def _order(port: str, channel: int) -> tuple[int, int]:
    return PORTS.index(port), channel


def _cubes(ids: set[int]) -> list[tuple[int, int]]:
    """(mask, value) rules that match exactly ``ids``: each the widest around the lowest id left."""
    out: list[tuple[int, int]] = []
    left = set(ids)
    while left:
        low = min(left)
        covers = {free: {low & ~free | i & free for i in range(ID_MASK + 1)} for free in range(ID_MASK + 1)}
        free = max((free for free, cover in covers.items() if cover <= ids), key=int.bit_count)
        out.append((ID_MASK & ~free, low & ~free))
        left -= covers[free]
    return out


# (slave port, id) -> (the master ports it takes, prioritized)
type _Flows = dict[tuple[tuple[str, int], int], tuple[frozenset[tuple[str, int]], bool]]


def _assign(tile: Tile, flows: _Flows, kept: set[tuple[str, int]]) -> tuple[list[Masters], list[Rules]]:
    """A tile's packet masters and rules."""
    parent: dict[tuple[str, int], tuple[str, int]] = {}

    def find(p: tuple[str, int]) -> tuple[str, int]:
        while parent.setdefault(p, p) != p:
            p = parent[p]
        return p

    for masters, _ in flows.values():
        first, *rest = sorted(masters, key=lambda p: _order(*p))
        for p in rest:
            parent[find(p)] = find(first)
    groups: dict[tuple[str, int], dict[frozenset[tuple[str, int]], bool]] = {}  # a tied group's master sets -> prioritized
    for masters, priority in flows.values():
        sets = groups.setdefault(find(next(iter(masters))), {})
        if sets.setdefault(masters, priority) != priority:
            raise NotImplementedError(f"tile {tile}: prioritized and other packets to the same ports")
    ordered = sorted(groups.values(), key=lambda s: min(_order(*p) for masters in s for p in masters))
    amsel: dict[frozenset[tuple[str, int]], tuple[int, int]] = {}
    plain = 0
    prioritized = 0
    for sets in ordered:
        if any(sets.values()):
            if len(sets) != 1 or prioritized:
                raise NotImplementedError(f"tile {tile}: several master sets of prioritized flows")
            prioritized = 1
            amsel[next(iter(sets))] = PRIORITY_AMSEL
            continue
        if len(sets) > MSELS:
            raise NotImplementedError(f"tile {tile}: {len(sets)} master sets on one arbiter")
        for msel, masters in enumerate(sorted(sets, key=lambda s: sorted(_order(*p) for p in s))):
            amsel[masters] = plain, msel
        plain += 1
    if plain > ARBITERS - prioritized:
        raise _Crowded(tile, plain)
    selected: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for masters, a in amsel.items():
        for p in masters:
            selected.setdefault(p, []).append(a)
    ids: dict[tuple[str, int], dict[tuple[int, int], set[int]]] = {}  # slave port -> (arbiter, msel) -> its ids
    for (slave, ident), (masters, _) in flows.items():
        ids.setdefault(slave, {}).setdefault(amsel[masters], set()).add(ident)
    rules: list[Rules] = []
    for slave, ways in sorted(ids.items(), key=lambda s: _order(*s[0])):
        slots = sorted((value, mask, *way) for way, members in ways.items() for mask, value in _cubes(members))
        if len(slots) > SLOTS:
            raise NotImplementedError(f"tile {tile}: packet ids on slave port {slave} that take {len(slots)} rules")
        rules.append((*slave, [(mask, value, arbiter, msel) for value, mask, arbiter, msel in slots]))
    return [(*p, sorted(selected[p]), p in kept) for p in sorted(selected, key=lambda p: _order(*p))], rules


def _transit(tile: Tile, flows: _Flows) -> set[Connection]:
    """The links a tile's packets only pass (module docstring), as circuit connections: their flows leave ``flows``."""
    ways: dict[tuple[str, int], set[frozenset[tuple[str, int]]]] = {}  # slave port -> its packets' master sets
    feeders: dict[tuple[str, int], set[tuple[str, int]]] = {}  # master port -> the slave ports that reach it
    for (slave, _), (masters, _) in flows.items():
        ways.setdefault(slave, set()).add(masters)
        for m in masters:
            feeders.setdefault(m, set()).add(slave)
    out: set[Connection] = set()
    for slave, sets in ways.items():
        ports = [slave, *(m for masters in sets for m in masters)]
        if len(sets) == 1 and all(p in DIRECTIONS and neighbor(tile, p) is not None for p, _ in ports) \
                and all(feeders[m] == {slave} for m in ports[1:]):
            out |= {(*slave, *m) for m in ports[1:]}
    passed = {c[:2] for c in out}
    for key in [k for k in flows if k[0] in passed]:
        del flows[key]
    return out


def _switchboxes(nets: list[_Net]) -> list[Switchbox]:
    g = _graph()
    connects: dict[Tile, set[Connection]] = {}
    mux: dict[Tile, set[Connection]] = {}
    packets: dict[Tile, _Flows] = {}
    kept: dict[Tile, set[tuple[str, int]]] = {}
    for net in nets:
        source_tile, source_port, source_channel = net.source
        if source_tile[1] == 0 and source_port == "DMA":
            mux.setdefault(source_tile, set()).add(("DMA", source_channel, "North", SHIM_DMA_SLAVE[source_channel]))
        for tile, port, channel in net.dests:
            if tile[1] == 0 and port == "DMA":
                mux.setdefault(tile, set()).add(("North", SHIM_DMA_MASTER[channel], "DMA", channel))
        if net.packet is None:
            for s, m in net.tree:
                tile, port, channel = g.slaves[s]
                connects.setdefault(tile, set()).add((port, channel, *g.masters[m][1:]))
            continue
        taken: dict[int, set[tuple[str, int]]] = {}
        for s, m in net.tree:
            taken.setdefault(s, set()).add(g.masters[m][1:])
        for s, masters in taken.items():
            tile, port, channel = g.slaves[s]
            packets.setdefault(tile, {})[(port, channel), net.packet] = frozenset(masters), net.priority
        if net.keep:
            for dest in net.dests:
                tile, port, channel = _exit(dest)
                kept.setdefault(tile, set()).add((port, channel))
    for tile, flows in packets.items():
        if passing := _transit(tile, flows):
            connects.setdefault(tile, set()).update(passing)
    out = []
    for tile in sorted({*connects, *mux, *packets}):
        masters, rules = _assign(tile, packets[tile], kept.get(tile, set())) if tile in packets else ([], [])
        if tile in connects or tile in packets:
            ordered = sorted(connects.get(tile, ()), key=lambda c: (_order(*c[:2]), _order(*c[2:])))
            out.append(Switchbox(tile, False, ordered, masters, rules))
        if tile in mux:
            out.append(Switchbox(tile, True, sorted(mux[tile], key=lambda c: (_order(*c[:2]), _order(*c[2:])))))
    return out


_ROUTED: dict[Hashable, list[Switchbox]] = {}  # (a library's designs repeat each other's flows)


def route(device: Device) -> None:
    """Fill ``device.switchboxes`` from its ``flows`` and ``packet_flows`` (NPU2), deterministically, and prove the
    result (``verify``)."""
    key = (tuple((f.source, f.dest) for f in device.flows),
           tuple((p.id, p.source, tuple(p.dests), p.keep_header, p.priority) for p in device.packet_flows),
           device.shared_receivers)
    boxes = _ROUTED.get(key)
    new = boxes is None
    if boxes is None:
        boxes = _Router(_nets(device)).run()
    device.switchboxes = [Switchbox(b.tile, b.mux, list(b.connects), list(b.masters), list(b.rules)) for b in boxes]
    present = set(device.tiles)
    device.tiles.extend(sorted({b.tile for b in boxes} - present))
    if new:
        verify(device)
        _ROUTED[key] = boxes


# --- verification -----------------------------------------------------------------------------------------------------


class _Box(NamedTuple):
    connects: dict[tuple[str, int], list[tuple[str, int]]]  # slave -> masters
    masters: dict[tuple[str, int], tuple[list[tuple[int, int]], bool]]  # master -> (amsels, flag)
    rules: dict[tuple[str, int], list[tuple[int, int, int, int]]]  # slave -> its rules in slot order


def _fail(tile: Tile, what: str) -> RouteError:
    return RouteError(f"tile {tile}: {what}")


def _check_box(s: Switchbox) -> _Box:
    """A switch's configuration as tables, its own limits checked."""
    tile = s.tile
    box = _Box({}, {}, {})
    used: set[tuple[str, int]] = set()  # master ports
    for src, src_channel, dst, dst_channel in s.connects:
        if not legal(tile, (src, src_channel), (dst, dst_channel)):
            raise _fail(tile, f"no connection {src} {src_channel} -> {dst} {dst_channel}")
        if (dst, dst_channel) in used:
            raise _fail(tile, f"master {dst} {dst_channel} fed twice")
        used.add((dst, dst_channel))
        box.connects.setdefault((src, src_channel), []).append((dst, dst_channel))
    for port, channel, amsels, flag in s.masters:
        if not 0 <= channel < num_masters(tile, port):
            raise _fail(tile, f"no master port {port} {channel}")
        if (port, channel) in used:
            raise _fail(tile, f"master {port} {channel} is circuit and packet switched, or listed twice")
        used.add((port, channel))
        if not amsels or len({a for a, _ in amsels}) != 1 or len(set(amsels)) != len(amsels):
            raise _fail(tile, f"master {port} {channel} takes not one arbiter: {amsels}")
        if not all(0 <= a < ARBITERS and 0 <= m < MSELS for a, m in amsels):
            raise _fail(tile, f"master {port} {channel}: no such arbiter or msel: {amsels}")
        box.masters[port, channel] = amsels, flag
    selected = {a for amsels, _ in box.masters.values() for a in amsels}
    for port, channel, rules in s.rules:
        if not 0 <= channel < num_slaves(tile, port):
            raise _fail(tile, f"no slave port {port} {channel}")
        if (port, channel) in box.connects or (port, channel) in box.rules:
            raise _fail(tile, f"slave {port} {channel} is circuit and packet switched, or listed twice")
        if not 1 <= len(rules) <= SLOTS:
            raise _fail(tile, f"slave {port} {channel}: {len(rules)} rules")
        for mask, value, arbiter, msel in rules:
            if not (0 <= mask <= ID_MASK and 0 <= value <= ID_MASK) or value & ~mask:
                raise _fail(tile, f"slave {port} {channel}: a rule that cannot match: {mask}, {value}")
            if (arbiter, msel) not in selected:
                raise _fail(tile, f"slave {port} {channel}: no master takes arbiter {arbiter} msel {msel}")
        box.rules[port, channel] = rules
    return box


class _Hop(NamedTuple):
    """A stream enters a switch: by its slave port ``port``, packets to ``amsel``."""

    tile: Tile
    port: tuple[str, int]
    amsel: tuple[int, int] | None


class _Leave(NamedTuple):
    """It leaves the switch by a master port."""

    tile: Tile
    port: tuple[str, int]


class _End(NamedTuple):
    """It ends in a tile's ``port``; ``kept``: whether a packet's header reaches it (None: a circuit)."""

    tile: Tile
    port: tuple[str, int]
    kept: bool | None


type _Used = tuple[str, Tile, tuple[str | int, ...]]  # a part of a switch's configuration: ("connect", tile, its fields)


def _walk(*, source: Channel, ident: int | None, boxes: dict[Tile, _Box], mux: dict[Tile, set[Connection]],
          used: set[_Used]) -> Iterator[_Hop | _Leave | _End]:
    """A stream from its source through the switches. ``used`` collects the configuration it goes through."""
    tile, port, channel = source
    if tile[1] == 0 and port == "DMA":
        into = [c for c in mux.get(tile, ()) if c[:2] == ("DMA", channel)]
        if len(into) != 1:
            raise _fail(tile, f"the shim mux does not take DMA {channel} into the switch")
        used.add(("mux", tile, into[0]))
        port, channel = "South", into[0][3]
    todo, seen = [(tile, port, channel)], set()
    while todo:
        tile, port, channel = todo.pop()
        if (tile, port, channel) in seen:
            raise _fail(tile, f"the stream of {source} enters {port} {channel} twice")
        seen.add((tile, port, channel))
        box = boxes.get(tile)
        if box is None:
            raise _fail(tile, f"the stream of {source} enters {port} {channel}, and the switch is not configured")
        if ident is None:
            if (port, channel) in box.rules:
                raise _fail(tile, f"the circuit stream of {source} enters the packet port {port} {channel}")
            outs = box.connects.get((port, channel), [])
            if not outs:
                raise _fail(tile, f"the stream of {source} stalls at {port} {channel}")
            used.update(("connect", tile, (port, channel, *out)) for out in outs)
            yield _Hop(tile, (port, channel), None)
        elif outs := box.connects.get((port, channel), []):
            if any(p not in DIRECTIONS or neighbor(tile, p) is None for p, _ in outs):
                raise _fail(tile, f"the packets of {source} end in the circuit port {port} {channel}")
            used.update(("connect", tile, (port, channel, *out)) for out in outs)
            yield _Hop(tile, (port, channel), None)
        else:
            for slot, (mask, value, arbiter, msel) in enumerate(box.rules.get((port, channel), ())):
                if ident & mask == value:
                    break
            else:
                raise _fail(tile, f"no rule of {port} {channel} takes packet {ident} of {source}")
            used.add(("rule", tile, (port, channel, slot)))
            outs = [p for p, (amsels, _) in box.masters.items() if (arbiter, msel) in amsels]
            used.update(("amsel", tile, (*p, arbiter, msel)) for p in outs)
            yield _Hop(tile, (port, channel), (arbiter, msel))
        for out, out_channel in outs:
            if not legal(tile, (port, channel), (out, out_channel)):
                raise _fail(tile, f"no connection {port} {channel} -> {out} {out_channel}")
            switched = box.masters.get((out, out_channel))  # (None: a circuit connection)
            kept = None if switched is None else keeps_header(tile, out, switched[1])
            yield _Leave(tile, (out, out_channel))
            far = neighbor(tile, out) if out in DIRECTIONS else None
            if far is not None:
                if kept is False:
                    raise _fail(tile, f"{out} {out_channel} drops the header of packet {ident} on its way")
                todo.append((far, DIRECTIONS[out][2], out_channel))
                continue
            end = out, out_channel
            if tile[1] == 0 and out == "South":
                ends = [c for c in mux.get(tile, ()) if c[:2] == ("North", out_channel)]
                if len(ends) > 1:
                    raise _fail(tile, f"the shim mux takes South {out_channel} twice")
                if ends:
                    used.add(("mux", tile, ends[0]))
                    end = "DMA", ends[0][3]
            elif out in DIRECTIONS:
                raise _fail(tile, f"the stream of {source} leaves the array by {out} {out_channel}")
            yield _End(tile, end, kept)


def verify(device: Device) -> tuple[int, int]:
    """Prove that ``device.switchboxes`` carry each flow and packet flow of the device to exactly its destinations,
    headers as asked, within the switches' ports, rule slots and arbiters; RouteError where they do not.

    Returns (the links between tiles the streams pass, summed over the streams; the distinct links they use)."""
    boxes: dict[Tile, _Box] = {}
    mux: dict[Tile, set[Connection]] = {}
    listed = set(device.tiles)
    for s in device.switchboxes:
        tile = s.tile
        if not (0 <= tile[0] < COLUMNS and 0 <= tile[1] < ROWS):
            raise _fail(tile, "outside the array")
        if tile not in listed:
            raise _fail(tile, "configured but not a tile of the device")
        if tile in (mux if s.mux else boxes):
            raise _fail(tile, "configured twice")
        if s.mux:
            if tile[1] != 0 or s.masters or s.rules:
                raise _fail(tile, "only a shim tile has a shim mux, and it has connections only")
            mux[tile] = set(s.connects)
            if not mux[tile] <= SHIM_MUX or len(mux[tile]) != len(s.connects):
                raise _fail(tile, f"no such shim mux connection, or one listed twice: {s.connects}")
        else:
            boxes[tile] = _check_box(s)

    # (source, id or None) -> (destinations, header kept, prioritized)
    streams: dict[tuple[Channel, int | None], tuple[set[Channel], bool | None, bool]] = {}
    ends: set[Channel] = set()
    for f in device.flows:
        if f.dest in ends:
            raise RouteError(f"two circuit flows end at {f.dest}")
        ends.add(f.dest)
        streams.setdefault((f.source, None), (set(), None, False))[0].add(f.dest)
    for p in device.packet_flows:
        if (p.source, None) in streams:
            raise RouteError(f"{p.source} is both a circuit and a packet source")
        dests, keep, priority = streams.setdefault((p.source, p.id), (set(), p.keep_header, p.priority))
        if (keep, priority) != (p.keep_header, p.priority):
            raise RouteError(f"packet flows {p.id} of {p.source} differ in keep_header or priority")
        dests.update(p.dests)

    used: set[_Used] = set()
    passed = 0
    links: set[Channel] = set()
    owners: dict[Channel, Channel | None] = {}  # master port -> its circuit's source, None: packets
    arbiters: dict[tuple[Tile, int], dict[tuple[tuple[str, int], Channel, int], tuple[frozenset[Channel], bool]]] = {}
    # -> {(slave port, source, id): (its destinations, prioritized)}
    for (source, ident), (dests, keep, priority) in streams.items():
        reached: list[Channel] = []
        for at in _walk(source=source, ident=ident, boxes=boxes, mux=mux, used=used):
            tile, (port, channel) = at.tile, at.port
            if isinstance(at, _Hop):
                if ident is None or at.amsel is None:
                    continue
                if priority and at.amsel != PRIORITY_AMSEL:
                    raise _fail(tile, f"the prioritized packets of {source} take arbiter and msel {at.amsel}")
                arbiters.setdefault((tile, at.amsel[0]), {})[at.port, source, ident] = frozenset(dests), priority
            elif isinstance(at, _Leave):
                if port in DIRECTIONS and neighbor(tile, port) is not None:
                    passed += 1
                    links.add((tile, port, channel))
                holder = source if ident is None else None
                if (owner := owners.setdefault((tile, port, channel), holder)) != holder:
                    raise _fail(tile, f"master {at.port} carries the streams of {owner or 'packets'} and {source}")
            else:
                if at.kept is not None and at.kept != keep:
                    raise _fail(tile, f"packet {ident} of {source}: header kept = {at.kept} at {at.port}, asked {keep}")
                reached.append((tile, port, channel))
        if sorted(reached) != sorted(dests):
            raise RouteError(f"the stream of {source} (id {ident}) reaches {sorted(reached)}, asked {sorted(dests)}")

    for (tile, arbiter), on in arbiters.items():
        items = list(on.items())
        for i, ((slave, source, ident), (dests, priority)) in enumerate(items):
            for (other, source2, ident2), (dests2, priority2) in items[i + 1:]:
                if slave == other:
                    continue
                drain = all(d[1] == "TileControl" for d in dests | dests2)
                loose = device.shared_receivers and not priority and bool(dests & dests2)
                if priority != priority2 or not (dests == dests2 or drain or loose):
                    raise _fail(tile, f"arbiter {arbiter} is shared by independent streams: {ident} of {source} "
                                      f"and {ident2} of {source2}")

    for tile, box in boxes.items():
        configured: list[_Used] = [("connect", tile, (*s, *m)) for s, ms in box.connects.items() for m in ms]
        configured += [("rule", tile, (*s, i)) for s, rules in box.rules.items() for i in range(len(rules))]
        configured += [("amsel", tile, (*p, *a)) for p, (amsels, _) in box.masters.items() for a in amsels]
        for item in configured:
            if item not in used:
                raise _fail(tile, f"no flow goes through the {item[0]} {item[2]}")
    for tile, connects in mux.items():
        for c in connects:
            if ("mux", tile, c) not in used:
                raise _fail(tile, f"no flow goes through the shim mux connection {c}")

    return passed, len(links)

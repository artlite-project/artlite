"""The cost model: cycles of a loop entry and of a call over the paths of their control flow.

One iteration of a loop of several blocks, and one call of a function, is a path through a graph of blocks: a loop's
from its header, its back edges removed, a function's from its entry block to a return; an inner loop is one node
(all its iterations: its prologue and epilogue blocks are the enclosing code's own), a block's calls add the callees'
cycles to it. The walks give the shortest path, the longest one, and the longest one that takes no unlikely edge: an
edge whose compiler probability (the assembly's basic-block address map) is below ``UNLIKELY`` of its block's
likeliest edge. That is the headline (``Cycles.value``); with no branch marked it is the longest path, an upper
bound. A loop of one block (every pipelined loop) costs its II plus its calls.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .demangle import demangle, demangle_short
from .report import FlowBlock, KernelReport, LoopReport, fmt_int

# An edge below this fraction of the probability of its block's likeliest edge is unlikely: [[likely]] / [[unlikely]]
# and __builtin_expect weigh 1:2000, a call of a [[gnu::cold]] function 1:16, a loop's exit 1:31, unreachable code ~0.
# The compiler's guesses for unmarked branches (a comparison with zero, of pointers, of floats) stay within 3:5.
UNLIKELY = 1 / 10


@dataclass(frozen=True)
class Cycles:
    """Cycles of a loop entry or of a call (a bundle is a cycle; loops run their trip counts, a maximum when they may
    exit early). ``value``, the headline: the longest path that takes no unlikely edge (``UNLIKELY``), the longest path
    when no branch is marked. ``bound``: a likely path costs less, or a loop may exit early (``value`` is an upper
    bound). ``min`` / ``max``: the shortest / the longest path over every edge (None: an unknown cost on the way)."""

    value: int
    bound: bool = False
    min: int | None = None
    max: int | None = None

    @property
    def likely(self) -> bool:
        """Unlikely edges skipped: the headline is below the longest path."""
        return self.max is None or self.value < self.max


def _add(a: int | None, b: int | None) -> int | None:
    return None if a is None or b is None else a + b


@dataclass(frozen=True)
class _Span:
    """Cycles over paths: the shortest, the shortest and the longest likely one (the headline), the longest (None:
    unknown); exits: a loop on the way may exit early."""

    min: int | None
    low: int | None
    high: int | None
    max: int | None
    exits: bool = False

    @staticmethod
    def of(value: int | None, *, bound: bool = False) -> _Span:
        """One cost; bound: an upper bound of unknown paths (the shortest unknown)."""
        return _Span(None, None, value, value) if bound else _Span(value, value, value, value)

    def __add__(self, other: _Span) -> _Span:
        return _Span(_add(self.min, other.min), _add(self.low, other.low), _add(self.high, other.high),
                     _add(self.max, other.max), self.exits or other.exits)

    def times(self, count: int, *, exits: bool = False) -> _Span:
        def scale(value: int | None) -> int | None:
            return None if value is None else count * value

        return _Span(scale(self.min), scale(self.low), scale(self.high), scale(self.max), self.exits or exits)

    def cycles(self) -> Cycles | None:
        if self.high is None:
            return None
        return Cycles(self.high, self.exits or self.low != self.high, self.min, self.max)


_ZERO = _Span.of(0)


@dataclass
class _Graph:
    """One iteration of a loop or one call of a function: nodes (layout indices of blocks; an inner loop is the index
    of its header) from ``start``, each with its edges (node, likely) and its ends (full, likely): a back edge ends a
    full iteration, an exit a partial one; a return ends a call."""

    start: int
    inner: dict[int, LoopReport]  # the nodes that are inner loops
    edges: dict[int, list[tuple[int, bool]]] = field(default_factory=dict)
    ends: dict[int, list[tuple[bool, bool]]] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)  # the nodes reached from start, in topological order

    def walk(
        self, cost: Callable[[int], int | None], *, likely: bool, longest: bool
    ) -> tuple[int | None, list[int]] | None:
        """The longest (or shortest) path's cycles and nodes, over the likely edges or every edge; None when no path
        ends. The shortest path ends a full iteration where one does. An unknown cost on a path makes the result
        unknown (cycles None)."""
        best: dict[int, int | None] = {self.start: cost(self.start)}  # (absent: not reached)
        back: dict[int, int] = {}
        for node in self.order:
            if node not in best:
                continue
            for succ, edge_likely in self.edges.get(node, []):
                if likely and not edge_likely:
                    continue
                value, known = _add(best[node], cost(succ)), best.get(succ, 0)
                if known is None:  # (an unknown cost on the way stays unknown)
                    continue
                if succ not in best or value is None or (value > known if longest else value < known):
                    best[succ], back[succ] = value, node
        ends = {node: [full for full, edge_likely in self.ends.get(node, []) if edge_likely or not likely]
                for node in best}
        candidates = [node for node, kinds in ends.items() if kinds and (longest or any(kinds))]
        if not longest and not candidates:
            candidates = [node for node, kinds in ends.items() if kinds]
        if not candidates:
            return None
        if any(best[node] is None for node in candidates):
            return None, []
        node = (max if longest else min)(candidates, key=lambda item: best[item] or 0)
        path = [node]
        while path[-1] in back:
            path.append(back[path[-1]])
        return best[node], path[::-1]


def _topological(start: int, edges: dict[int, list[tuple[int, bool]]]) -> list[int] | None:
    """The nodes reached from start in topological order; None on a cycle."""
    reached, todo = {start}, [start]
    while todo:
        for succ, _ in edges.get(todo.pop(), []):
            if succ not in reached:
                reached.add(succ)
                todo.append(succ)
    degree = dict.fromkeys(reached, 0)
    for node in reached:
        for succ, _ in edges.get(node, []):
            degree[succ] += 1
    order, ready = [], [node for node in reached if not degree[node]]
    while ready:
        node = ready.pop()
        order.append(node)
        for succ, _ in edges.get(node, []):
            degree[succ] -= 1
            if not degree[succ]:
                ready.append(succ)
    return order if len(order) == len(reached) else None


@dataclass
class Iteration:
    """One iteration of a loop: its cycles and the terms of the headline path (the loop's own bundles, its inner
    loops, its calls: None when not on it), or the loop's terms when that path is unknown."""

    span: _Span
    bundles: int | None
    inner: int | None = None
    calls: int | None = None
    has_inner: bool = False  # (the terms: inner loops on the path, of unknown cost when inner is None)
    has_calls: bool = False
    path: bool = True  # the terms are the headline path's (False: every block's)

    def terms(self) -> list[str]:
        out = [fmt_int(self.bundles)]
        if self.has_inner:
            out.append("inner loops" if self.inner is None else str(self.inner))
        if self.has_calls:
            out.append("calls" if self.calls is None else str(self.calls))
        return out


class CostModel:
    """Cycle estimates (a bundle is a cycle) of loops and of calls to the kernel's functions (the module docstring).
    None where a trip count or a callee (outside the kernel, recursion) is unknown."""

    def __init__(self, report: KernelReport) -> None:
        self.report = report
        headers = {(loop.function, loop.header) for loop in report.loops if loop.header}
        self.children: dict[tuple[str, str | None], list[LoopReport]] = {}
        self.by_header: dict[tuple[str, str], LoopReport] = {}
        for loop in report.loops:
            parent = loop.parent if (loop.function, loop.parent) in headers else None
            self.children.setdefault((loop.function, parent), []).append(loop)
            if loop.header:
                self.by_header[(loop.function, loop.header)] = loop
        self.indices: dict[str, dict[str, int]] = {}
        self.calls_of: dict[str, _Span | None] = {}
        self.iterations: dict[tuple[int, bool], Iteration] = {}
        self.graphs: dict[tuple[str, str | None], _Graph | None] = {}

    def nested(self, loop: LoopReport) -> list[LoopReport]:
        return self.children.get((loop.function, loop.header), []) if loop.header else []

    def has_calls(self, loop: LoopReport) -> bool:
        return bool(loop.callees) or any(self.has_calls(child) for child in self.nested(loop))

    # the graphs

    def index(self, function: str) -> dict[str, int]:
        """The layout index of each block of a function by its label."""
        if function not in self.indices:
            self.indices[function] = {block.ref: index for index, block in enumerate(self.report.flow[function])}
        return self.indices[function]

    def _node(self, function: str, index: int, within: str | None) -> int | None:
        """Block index's node in the graph of the loop with header ``within`` (None: of the function): the block,
        or the inner loop that holds it (its header's index); None when the block is outside that loop."""
        header, child = self.report.flow[function][index].loop, None
        while header is not None and header != within:
            loop = self.by_header.get((function, header))
            child, header = header, loop.parent if loop is not None else None
            if header is not None and (function, header) not in self.by_header:
                header = None
        if header != within:
            return None
        return index if child is None else self.index(function).get(child)

    def graph(self, function: str, within: LoopReport | None) -> _Graph | None:
        """One iteration of a loop (within) or one call of a function; None without the function's flow or when the
        blocks left after collapsing the inner loops still have a cycle."""
        key = (function, within.header if within is not None else None)
        if key not in self.graphs:
            self.graphs[key] = self._graph(function, within)
        return self.graphs[key]

    def _graph(self, function: str, within: LoopReport | None) -> _Graph | None:
        flow: list[FlowBlock] | None = self.report.flow.get(function)
        if not flow:
            return None
        header = within.header if within is not None else None
        start = self.index(function).get(header) if header is not None else 0
        if start is None:
            return None
        graph = _Graph(start, {})
        for index, block in enumerate(flow):
            node = self._node(function, index, header)
            if node is None:
                continue
            inside = block.loop != header  # (a block of an inner loop: its node is the loop)
            if inside:
                graph.inner[node] = self.by_header[(function, flow[node].ref)]
            top = max((p for _, p in block.succs if p is not None), default=None)
            for succ, probability in block.succs:
                # (an inner loop's exits are taken: only the own blocks' branches are weighed)
                likely = inside or probability is None or not top or probability >= UNLIKELY * top
                if header is not None and succ == start:
                    graph.ends.setdefault(node, []).append((True, likely))
                    continue
                target = self._node(function, succ, header)
                if target is None:
                    graph.ends.setdefault(node, []).append((False, likely))
                elif target != node:
                    graph.edges.setdefault(node, []).append((target, likely))
            if header is None and not block.succs and not inside:
                graph.ends.setdefault(node, []).append((True, True))  # (a return)
        order = _topological(start, graph.edges)
        if order is None:
            return None
        graph.order = order
        return graph

    def _span(self, graph: _Graph, cost: Callable[[int], _Span]) -> tuple[_Span, list[int]]:
        """The four walks over a graph whose nodes cost cost(node), and the headline's path."""
        costs = {node: cost(node) for node in graph.order}

        def run(metric: str, *, likely: bool, longest: bool) -> tuple[int | None, list[int]]:
            def pick(node: int) -> int | None:
                return getattr(costs[node], metric)

            found = graph.walk(pick, likely=likely, longest=longest)
            if found is None and likely:  # (every path takes an unlikely edge)
                found = graph.walk(pick, likely=False, longest=longest)
            return found or (None, [])

        shortest, low, (high, path), longest = (
            run("min", likely=False, longest=False)[0],
            run("low", likely=True, longest=False)[0],
            run("high", likely=True, longest=True),
            run("max", likely=False, longest=True)[0],
        )
        return _Span(shortest, low, high, longest, any(span.exits for span in costs.values())), path

    # loops

    def _block_cost(self, block: FlowBlock, *, calls: bool) -> _Span:
        span = _Span.of(block.bundles)
        for callee in block.calls if calls else []:
            span += self.function(callee) or _Span.of(None)
        return span

    def iteration(self, loop: LoopReport, *, calls: bool) -> Iteration:
        """One iteration of the loop: its II (a loop of several blocks: its paths), its inner loops and calls."""
        key = (id(loop), calls)
        if key not in self.iterations:
            self.iterations[key] = self._iteration(loop, calls=calls)
        return self.iterations[key]

    def _iteration(self, loop: LoopReport, *, calls: bool) -> Iteration:
        nested = self.nested(loop)
        graph = self.graph(loop.function, loop) if loop.ii is None and loop.num_blocks > 1 else None
        if graph is not None:
            flow = self.report.flow[loop.function]

            def cost(node: int) -> _Span:
                if node in graph.inner:
                    return self.steady(graph.inner[node], calls=calls)
                return self._block_cost(flow[node], calls=calls)

            span, path = self._span(graph, cost)
            if span.high is not None:
                on_inner = [node for node in path if node in graph.inner]
                on_calls = [callee for node in path if node not in graph.inner for callee in flow[node].calls]
                return Iteration(
                    span,
                    sum(flow[node].bundles for node in path if node not in graph.inner),
                    sum(self.steady(graph.inner[node], calls=calls).high or 0 for node in on_inner),
                    sum((self.function(callee) or _ZERO).high or 0 for callee in on_calls) if calls else None,
                    has_inner=bool(on_inner),
                    has_calls=calls and bool(on_calls),
                )
        # a loop of one block, or its flow unknown: every block counted, an upper bound when it branches
        body = loop.ii if loop.ii is not None else loop.body_bundles
        span = _Span.of(body, bound=loop.branches and loop.num_blocks > 1)
        inner_span = sum((self.steady(child, calls=calls) for child in nested), _ZERO)
        call_span = sum((self.function(callee) or _Span.of(None) for callee in loop.callees), _ZERO)
        span += inner_span
        if calls:
            span += call_span
        return Iteration(span, body, inner_span.high, call_span.high if calls else None, has_inner=bool(nested),
                         has_calls=calls and bool(loop.callees), path=loop.num_blocks == 1)

    def steady(self, loop: LoopReport, *, calls: bool) -> _Span:
        """All iterations of one entry into the loop."""
        iters = loop.effective_iters()
        if iters is None:
            return _Span.of(None)
        return self.iteration(loop, calls=calls).span.times(iters, exits=exits_early(loop))

    def entry(self, loop: LoopReport) -> tuple[Iteration, bool] | None:
        """One iteration with calls (without them when a callee's cost is unknown) and whether it has them; None when
        even the bundles are unknown."""
        with_calls = self.iteration(loop, calls=True)
        if with_calls.span.high is not None:
            return with_calls, True
        bare = self.iteration(loop, calls=False)
        return (bare, False) if bare.span.high is not None else None

    def loop_cycles(self, loop: LoopReport) -> Cycles | None:
        """Cycles of one entry into the loop: P + iterations x (II or path, inner loops, calls) + E."""
        found = self.entry(loop)
        iters = loop.effective_iters()
        if found is None or iters is None:
            return None
        edges = _Span.of(loop.prologue_cycles + (loop.epilogue_bundles or 0))
        return (edges + found[0].span.times(iters, exits=exits_early(loop))).cycles()

    # functions

    def function(self, name: str) -> _Span | None:
        """One call of a function of the kernel."""
        if name not in self.calls_of:
            self.calls_of[name] = None  # (while it is being evaluated: recursion is unknown)
            self.calls_of[name] = self._function(name)
        return self.calls_of[name]

    def _function(self, name: str) -> _Span | None:
        outside = self.report.outside_loops.get(name)
        if outside is None:
            return None
        top = self.children.get((name, None), [])
        graph = self.graph(name, None)
        if graph is not None:
            flow = self.report.flow[name]

            def cost(node: int) -> _Span:
                if node in graph.inner:
                    return self.steady(graph.inner[node], calls=True)
                return self._block_cost(flow[node], calls=True)

            span, _ = self._span(graph, cost)
        else:  # (every block counted)
            bundles, callees, branches = outside
            span = _Span.of(bundles, bound=branches)
            span = sum((self.steady(loop, calls=True) for loop in top), span)
            span = sum((self.function(callee) or _Span.of(None) for callee in callees), span)
        return span if span.high is not None else None

    def unknown(self, name: str) -> str:
        """Why a call of a function has no cost ("" when it has one), down to the callee that has none by itself."""
        root, seen = name, {name}
        while self.function(root) is None:
            where = "" if root == name else f" in {demangle_short(root)}"
            if root.startswith("*"):
                return "indirect call"
            if root not in self.report.outside_loops:
                return "not in this kernel" if root == name else f"{demangle_short(root)} is not in this kernel"
            loops = [loop for loop in self.report.loops if loop.function == root]
            if any(loop.effective_iters() is None for loop in loops):
                return f"runtime trip count{where}"
            callees = [*self.report.outside_loops[root][1], *(callee for loop in loops for callee in loop.callees)]
            callee = next((callee for callee in callees if self.function(callee) is None), None)
            if callee is None or callee in seen:
                return f"recursion{where}" if callee is not None else f"unknown{where}"
            root = callee
            seen.add(root)
        return ""

    def call(self, name: str) -> Cycles | None:
        span = self.function(name)
        return None if span is None else span.cycles()


def exits_early(loop: LoopReport) -> bool:
    """The loop may leave before its trip count: the count is a maximum (a ZOL's count is exact)."""
    return loop.hw_iters is None and (loop.early_exit or (loop.branches and loop.num_blocks == 1))


def cycles_text(cycles: Cycles) -> str:
    """A cost as printed: the headline, '<=' when an upper bound; its paths' range when they differ."""
    text = f"{'<= ' if cycles.bound else ''}{cycles.value} cy"
    if cycles.likely:
        return f"{text} likely (paths {fmt_int(cycles.min)}..{fmt_int(cycles.max)})"
    if cycles.min != cycles.value:
        return f"{text} (shortest {fmt_int(cycles.min)})"
    return text


def loop_cycles(report: KernelReport, loop: LoopReport) -> Cycles | None:
    """Cycles of one entry into the loop as its printed cost (``Cycles``: the headline path, its shortest and longest
    paths; without the calls when a callee's cost is unknown). None without a trip count."""
    return CostModel(report).loop_cycles(loop)


def function_symbol(report: KernelReport, name: str) -> str | None:
    """The symbol of a function of the report by its symbol, its name as printed (``demangle_short``, e.g.
    ``scale<16>``) or its demangled signature; None when no function has that name. ValueError when several do."""
    symbols = list(dict.fromkeys([*report.functions, *report.outside_loops]))
    if name in symbols:
        return name
    for spell in (demangle_short, demangle):
        found = [symbol for symbol in symbols if spell(symbol) == name]
        if len(found) > 1:
            raise ValueError(f"{name!r} names several functions: {', '.join(found)}")
        if found:
            return found[0]
    return None


def call_cycles(report: KernelReport, function: str) -> Cycles | None:
    """Cycles of one call of a function of the kernel (its code outside loops, its loops and its calls, over its
    paths: ``Cycles``), named by its symbol or its demangled name (``function_symbol``). None when the function, a
    trip count or a callee is unknown."""
    symbol = function_symbol(report, function)
    return None if symbol is None else CostModel(report).call(symbol)

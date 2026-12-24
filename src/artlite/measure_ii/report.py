"""The report's data: loops, blocks, source loops, the kernel report, and how a loop is named and ordered."""

import functools
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .demangle import block_label, demangle_short
from .slots import SlotCounts, count_slots


@dataclass
class LoopReport:
    """One loop, described by its final (post-everything) compiler state."""

    function: str = ""
    block: str = ""  # IR name of the loop header (normalized, no bb.N. prefix)
    mbb: int | None = None  # machine basic block number of the header
    # the header's number in the final remark (bb.N): the scheduler's, as llvm-aie's debug output names it
    sched_block: int | None = None
    sched: str = "none"  # "pre-RA" | "post-RA" | "none"
    ii: int | None = None  # final II (post-RA) or final loop-body length (pre-RA)
    ns: int = 1
    prologue_bundles: int | None = None
    epilogue_bundles: int | None = None
    prologue_block: str = ""  # the remark's label of the prologue block (bb.N.name)
    epilogue_block: str = ""
    # the prologue block is another loop's epilogue (the block between consecutive loops): its bundles count in
    # that loop's cost, not here; the loop as printed ("for.body @kernel.cc:40")
    prologue_of: str = ""
    body_bundles: int | None = None  # the loop's own blocks (not its inner loops'), ground truth from aie-asm-printer
    body_bytes: int | None = None
    zol: bool | None = None
    hw_iters: int | None = None  # ZOL executions recovered from assembly (lc)
    kernel_line: int | None = None  # loop-statement line in the compiled source
    source_trip: int | None = None  # trip count parsed from the source for-header
    source_ref: str = ""  # "file:line" of the loop statement (also when in a header)
    call_site: str = ""  # an inlined helper's loop: "kernel.cc:L" of the call in the measured file
    min_count: bool = False  # a pragma of the statement gives its minimum iteration count
    search_ii: int | None = None  # the pre-RA pipeliner's plan (before code generation), for reference
    prereject_reasons: list[str] = field(default_factory=list)  # why the pre-RA pipeliner left the loop
    # spill code in the loop's own blocks, as asm instructions: a spill of a
    # 2048-bit accumulator is four 64-byte stores (regalloc counts it once)
    loop_spills: int = 0
    loop_reloads: int = 0
    spill_bytes: int = 0
    reload_bytes: int = 0
    # the calls of one iteration of its own blocks (a symbol each, "*p4": an indirect one; tail calls and soft-float
    # helpers such as __mulsf3 included): their cycles are not in the bundle count
    callees: list[str] = field(default_factory=list)
    header: str = ""  # asm label of the header block (".LBBf_n"); "" when not located in the assembly
    depth: int = 1  # nesting depth in the final code
    parent: str | None = None  # header label of the enclosing loop
    inner: list[str] = field(default_factory=list)  # header labels of the directly nested loops
    num_blocks: int = 1  # blocks of the loop, those of its inner loops included
    # conditional jumps besides the back edge (an if, a break): not every bundle runs every iteration
    branches: bool = False
    early_exit: bool = False  # a break, return or goto in the loop statement: source_trip is a maximum
    # the bundles of the loop's own blocks in the assembly, each a list of its instructions
    asm_body: list[list[str]] = field(default_factory=list, repr=False)

    @property
    def key(self) -> tuple[str, str]:
        return self.function, self.block

    @functools.cached_property
    def slots(self) -> SlotCounts:
        """The ops of the loop's own blocks per issue slot and shared port; its ``bound`` is what the II of a one-block
        loop cannot go below."""
        return count_slots(self.asm_body)

    @property
    def slack(self) -> int:
        """The cycles of an iteration above the resource bound; 0 for a loop of several blocks or with calls."""
        if self.num_blocks > 1 or self.ii is None or self.callees:
            return 0
        return max(0, self.ii - self.slots.bound)

    @property
    def trip_count(self) -> int | None:
        """Best estimate of source-level trip count (peeling undone)."""
        if self.hw_iters is None:
            return self.source_trip
        if self.sched in {"pre-RA", "post-RA"} and self.ns > 1:
            return self.hw_iters + self.ns - 1
        return self.hw_iters

    @property
    def name(self) -> str:
        return f"{demangle_short(self.function)}::{block_label(self.block)}"

    def effective_iters(self) -> int | None:
        """Steady-state loop executions feeding the cost model."""
        if self.hw_iters is not None:
            return self.hw_iters
        iters = self.source_trip
        if iters is None:
            return None
        if self.sched in {"pre-RA", "post-RA"} and self.ns > 1:
            # Source-derived trips: the pipeliner peels NS-1 iterations.
            return max(0, iters - (self.ns - 1))
        return iters

    @property
    def prologue_cycles(self) -> int:
        """The prologue's bundles in this loop's cost: 0 when they count as another loop's epilogue."""
        return 0 if self.prologue_of else self.prologue_bundles or 0


@dataclass
class BlockInfo:
    name: str  # IR name of the block
    bundles: int = 0
    bytes: int = 0
    schedule: tuple[int, int] | None = None  # a loop block of the layout: the (II, NS) the post-RA scheduler committed


@dataclass
class FlowBlock:
    """A block of a function's control flow in layout order: what the cost model's paths go through."""

    ref: str  # asm label (".LBBf_n") or "%bb.N"
    bundles: int
    calls: list[str]  # callee symbols
    # successors (layout indices) with the compiler's probability of each edge (None: unknown, no address map)
    succs: list[tuple[int, float | None]]
    loop: str | None  # header label of the innermost loop that holds the block; None outside loops


@dataclass(eq=False)
class SourceLoop:
    """A loop of the pre-RA pipeliner remarks, known by its statement's source location."""

    function: str
    path: str  # DebugLoc file as the remark spells it
    line: int
    column: int = 0
    end_line: int | None = None  # last line of the loop statement, parsed from the source
    min_count: bool = False  # a pragma in front of it gives its minimum iteration count
    exits: bool = False  # a break, return or goto in its body: the header's trip count is a maximum
    trip: int | None = None  # constant trip count of its for-header
    num_blocks: int | None = None  # rejected as "Not a single basic block: N"
    reasons: list[str] = field(default_factory=list)  # pre-RA rejection reasons
    search_ii: int | None = None  # "Schedule found with Initiation Interval"
    search_block: str = ""  # IR name of the block that schedule is for

    @property
    def file(self) -> str:
        return Path(self.path).name

    @property
    def ref(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass
class KernelReport:
    source: Path
    cmd: str = ""  # of the compile
    returncode: int = 0
    yaml_path: Path | None = None
    clean_assembly: Path | None = None
    annotated_assembly: Path | None = None
    loops: list[LoopReport] = field(default_factory=list)
    layout: dict[str, list[BlockInfo]] = field(default_factory=dict)  # per function: its blocks in layout order
    functions: list[str] = field(default_factory=list)  # in assembly order
    source_loops: dict[str, list[SourceLoop]] = field(default_factory=dict)
    unattributed_loops: list[LoopReport] = field(default_factory=list)  # source loops no final loop matched
    # per function, its blocks outside loops: (bundles, callee symbols, has conditional branches)
    outside_loops: dict[str, tuple[int, list[str], bool]] = field(default_factory=dict)
    flow: dict[str, list[FlowBlock]] = field(default_factory=dict)  # per function, its blocks in layout order
    stack_bytes: dict[str, int] = field(default_factory=dict)
    bankless_loads: Counter[str] = field(default_factory=Counter)  # per function: loads without a data-memory bank
    diagnostics: list[str] = field(default_factory=list)  # the compiler's warnings and errors, a line each
    issues: list[str] = field(default_factory=list)  # what no loop's own lines show; errors first
    parse_error: str | None = None
    trip_count: int = 32  # the trip count the slack ranking takes for a loop of unknown trip count


def fmt_int(value: int | None) -> str:
    return "-" if value is None else str(value)


def loop_where(loop: LoopReport) -> str:
    """ @file:line of the loop statement (an inlined helper's loop: and its call site), @?."""
    if not loop.source_ref:
        return " @?"
    return f" @{loop.source_ref}" + (f" via {loop.call_site}" if loop.call_site else "")


def loop_name(loop: LoopReport) -> str:
    return f"{block_label(loop.block)}{loop_where(loop)}"


def _source_line(loop: LoopReport) -> float:
    """A loop's line in the measured file: its statement's, or the call's of the header helper it was inlined from."""
    if loop.kernel_line is not None:
        return loop.kernel_line
    return int(loop.call_site.rpartition(":")[2]) if loop.call_site else math.inf


def tree_order(loops: list[LoopReport], *, by_layout: bool = False) -> list[LoopReport]:
    """Loops as a depth-first walk of the nesting, siblings by source line (which a schedule does not move) or, by_layout,
    in the order of the code (``KernelReport.loops``'s)."""
    headers = {loop.header for loop in loops if loop.header}
    children: dict[str | None, list[LoopReport]] = {}
    for loop in loops:
        children.setdefault(loop.parent if loop.parent in headers else None, []).append(loop)
    for siblings in children.values() if not by_layout else []:
        siblings.sort(key=lambda item: (_source_line(item), item.mbb or 0))
    order: list[LoopReport] = []
    seen: set[int] = set()

    def visit(parent: str | None) -> None:
        for loop in children.get(parent, []):
            if id(loop) not in seen:
                seen.add(id(loop))
                order.append(loop)
                if loop.header:
                    visit(loop.header)

    visit(None)
    order.extend(loop for loop in loops if id(loop) not in seen)
    return order

"""Measure AIE loop schedules from LLVM optimization records and assembly.

Loop model (from llvm-aie's sources and the emitted assembly):

- One compile gives everything: the assembly, the optimization record
  (``-fsave-optimization-record``, which implies line tables: ``.loc``
  directives give each bundle's source line) and the basic-block address map
  (``compilation.BRANCH_PROBABILITIES``: after each function its blocks'
  successors with the compiler's branch probabilities). None of it changes an
  instruction; ``<src>.s`` is that assembly without them, for reading.
- The loops are the final code's loops. The asm printer's loop comments
  (``=>This Loop Header: Depth=N``, ``Parent Loop``, ``in Loop: Header=``)
  give every loop header, its nesting and its blocks, including multi-block
  branch loops that no remark names by block.
- The per-loop *final* result is a single ``!Passed`` remark
  ``Pass: pipeliner, Name: schedule`` with a ``Pipeliner`` argument, emitted by
  ``AIEInterBlockScheduling::emitLoopRemarks`` after both pipeliners and
  register allocation have run, for single-block loops only.
  ``Pipeliner: postpipeliner`` = post-RA pipelined (II/NS from the schedule),
  ``Pipeliner: prepipeliner`` = pre-RA pipelined (II = actual loop-region
  length after code generation, NS from metadata), ``Pipeliner: loop-aware``
  = the loop stayed unpipelined. Prologue/Epilogue block names and bundle
  counts are included for all three cases. The remark names the loop block
  ``bb.N.<IR name>``; block numbers can change before the asm printer runs,
  and a pre-RA pipelined loop's prologue keeps its IR name, so the remark
  goes to the loop header the asm printer reports with that IR name, II and
  NS, else to the loop of that IR name, in layout order.
- The pre-RA MachinePipeliner remarks (``canPipelineLoop``, ``schedule``)
  know a loop only by a source location (``MachineLoop::getStartLoc``). The
  pipeliner visits every loop once, in the order of LLVM's loop tree, and
  ends each one's remarks with a terminal one: the k-th loop it reports is the
  k-th of ``asm.pipeliner_order`` over the final code's control flow. The
  location is the loop statement's, or its header's branch's; an outer loop
  can carry that of the loop that starts its body: it moves to the statement
  around its inner loops (``match``).
  ``!Analysis ... "Schedule found with Initiation Interval"`` is the pre-RA
  *search* result: a plan made before code generation and register
  allocation, often shorter than the generated loop; a note, never the
  schedule.
- Why a one-block loop stayed unpipelined (``diagnosis``) follows from what
  the two pipeliners accept. The pre-RA one says it in its remarks, except
  ``The loop structure is not supported``: a lock instruction, or no known
  minimum trip count of 2 or more. The post-RA one says nothing; it takes
  zero-overhead loops without calls and lock instructions, starts at the
  busiest slot's count (``SlotCounts.search_start``; it does not count the
  shared ports) and tries 20 IIs, none above 60. Without a known trip count
  or a pragma that gives its minimum, both take it as 1: no stages overlap.
- A zero-overhead loop (ZOL) starts at the label written to ``ls``.
  ``aie-asm-printer !Analysis`` reports each block's BundleCount/ByteCount per
  region, in layout order, and on a scheduled loop block's first region the
  II and NS of its final remark.
- Hardware-loop trip counts are recovered from the assembly: a ZOL is set up
  by ``add.nc lc, rX, #imm`` and executes exactly ``lc`` times. The register
  value is read with start-of-bundle semantics (a ``mov`` to rX in the same
  bundle is not visible to the ``add.nc``). For pipelined loops the pipeliner
  peels ``NS-1`` iterations into prologue+epilogue, so the source trip count
  is ``lc + (NS-1)``.
- The assembly's ``N-byte [Folded] Spill/Reload`` comments count
  instructions: a register wider than 64 bytes moves in 64-byte parts (a
  2048-bit accumulator spill is 4 stores).
- Costs count a bundle as a cycle, over paths: a loop's iteration and a call
  go through their blocks, an inner loop (all its iterations) and a block's
  calls counted where the path meets them; the headline is the longest path
  that takes no edge marked unlikely ([[unlikely]], __builtin_expect, a cold
  callee), shown with the shortest and the longest path (``costs``). The
  remark's prologue and epilogue are whole blocks (the preheader, the exit):
  between two consecutive loops one block is the first one's epilogue and the
  second one's prologue; it counts in the first loop's cost only.
- The asm printer's comment on a ``.loc`` lists the inlining chain of the
  bundle (``vector.hpp:1098:29 @[ kernel_lib.h:41:27 @[ kernel.cc:315:9 ] ]``):
  the frame in the measured file after the one in a loop's statement is the
  call site of an inlined helper's loop.

Modules, in the order a kernel goes through them: ``compilation`` (the compile), ``remarks`` (the YAML record), ``asm``
(functions, blocks, loops and ZOL trip counts of the assembly), ``statements`` and ``trips`` (the loop statements and
constant trip counts of the sources, on ``artlite.cxx_scan``), ``match`` (source loops to final loops), ``costs``,
``slots`` (issue slots and shared ports), ``diagnosis`` (why a loop is slower than it could be, the warnings),
``render`` (the printed report), ``driver`` (``measure``); ``report`` holds the data classes and ``demangle`` the
symbol names.
"""

from .costs import Cycles, call_cycles, loop_cycles
from .driver import measure
from .report import KernelReport, LoopReport, SourceLoop
from .slots import PORTS, SLOTS, SlotCounts, count_slots, ports_of, slot_of

__all__ = [
    "PORTS",
    "SLOTS",
    "Cycles",
    "KernelReport",
    "LoopReport",
    "SlotCounts",
    "SourceLoop",
    "call_cycles",
    "count_slots",
    "loop_cycles",
    "measure",
    "ports_of",
    "slot_of",
]

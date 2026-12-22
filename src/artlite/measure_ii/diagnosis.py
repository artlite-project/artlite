"""What a loop's schedule lacks and why: the reason it stayed unpipelined, what keeps its stages from overlapping, its
spill code and calls, where the cycles above the resource bounds are, and the kernel's warnings."""

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .costs import CostModel, cycles_text
from .demangle import demangle_short
from .report import KernelReport, LoopReport

# llvm-aie's post-RA pipeliner tries MAX_TRIES IIs from the busiest slot's count up, none above MAX_II (the defaults of
# -aie-postpipeliner-maxtry-ii and -aie-postpipeliner-maxii)
MAX_II = 60
MAX_TRIES = 20
_LOCK = re.compile(r"(?:acq|rel)(?:\.\w+)?\s")
# the pre-RA pipeliner's remarks: what they say of a loop
_DISABLED = "Disabled by Pragma."
_UNSUPPORTED = "The loop structure is not supported"  # (no known minimum trip count of 2 or more, a lock instruction)
_NOT_FOUND = "Unable to find schedule"


def has_locks(loop: LoopReport) -> bool:
    return any(_LOCK.match(instruction) for bundle in loop.asm_body for instruction in bundle)


def lacks_min_count(loop: LoopReport) -> bool:
    """No minimum trip count is known for a hardware loop: both pipeliners then take it as 1, which leaves no iteration
    to overlap with."""
    return bool(loop.zol) and loop.trip_count is None and not loop.min_count


def unpipelined_reason(loop: LoopReport) -> str:
    """Why a one-block loop stayed unpipelined, from the rules of llvm-aie's two pipeliners: neither takes a loop with
    lock instructions or calls, the post-RA one needs a zero-overhead loop. "" for a loop with calls."""
    if has_locks(loop):
        return "lock instructions"
    if loop.callees:
        return ""
    before = {_DISABLED: "disabled by pragma", _NOT_FOUND: "no schedule"}
    reasons = [before.get(reason, reason) for reason in loop.prereject_reasons if reason != _UNSUPPORTED]
    parts = [f"pre-RA: {', '.join(reasons)}"] if reasons else []
    if lacks_min_count(loop):
        parts.append("no minimum trip count known (AIE_LOOP_MIN_ITERATION_COUNT)")
    start = loop.slots.search_start
    if not loop.zol:
        parts.append("post-RA: not a zero-overhead loop")
    elif start > MAX_II:
        parts.append(f"post-RA: slot count {start} > {MAX_II}, the largest II tried")
    else:
        parts.append(f"post-RA: no schedule at II {start}..{min(start + MAX_TRIES - 1, MAX_II)}")
    return "; ".join(parts)


def schedule_notes(loop: LoopReport) -> list[str]:
    """What a pipelined loop's schedule lost, besides its slack."""
    notes = []
    if loop.ns == 1 and loop.slack and lacks_min_count(loop):
        notes.append("no overlap (NS=1): no minimum trip count known (AIE_LOOP_MIN_ITERATION_COUNT)")
    if loop.sched == "pre-RA" and loop.search_ii is not None and loop.ii is not None and loop.search_ii < loop.ii:
        notes.append(f"the pre-RA plan had II={loop.search_ii}; code generation and register allocation added "
                     f"{loop.ii - loop.search_ii}")
    return notes


def spill_text(loop: LoopReport) -> str:
    """The spill code of the loop's own blocks, per iteration (instructions: a 2048-bit register moves in four)."""
    parts = [f"{count} {name}{'s' if count > 1 else ''} ({size} B)"
             for count, name, size in ((loop.loop_spills, "store", loop.spill_bytes),
                                       (loop.loop_reloads, "load", loop.reload_bytes)) if count]
    return ", ".join(parts)


def notable_spills(loop: LoopReport) -> bool:
    """Spill code that costs cycles: any in a loop of one block, vectors in others and around calls (they reload their
    pointers)."""
    count, size = loop.loop_spills + loop.loop_reloads, loop.spill_bytes + loop.reload_bytes
    return count > 0 and (size > 8 * count or (loop.num_blocks == 1 and not loop.callees))


def calls_text(loop: LoopReport, costs: CostModel) -> str:
    """The calls of one iteration with the cycles of each, or why they are unknown."""
    parts = []
    for callee, count in Counter(loop.callees).items():
        cycles = costs.call(callee)
        cost = costs.unknown(callee) if cycles is None else cycles_text(cycles) + (" each" if count > 1 else "")
        name = demangle_short(callee) if cost != "indirect call" else callee
        parts.append(f"{name}{f' x{count}' if count > 1 else ''} ({cost})")
    return ", ".join(parts)


@dataclass(frozen=True)
class Slack:
    """The cycles of a loop above its resource bound in one call of its function."""

    loop: LoopReport
    cycles: int
    entries: int  # of the loop, in one call
    assumed: bool  # an unknown trip count on the way was taken as KernelReport.trip_count


def ranked_slack(report: KernelReport) -> list[Slack]:
    """The loops with slack, the most cycles per call of their function first."""
    by_header = {(loop.function, loop.header): loop for loop in report.loops if loop.header}
    found = []
    for loop in report.loops:
        if not loop.slack or has_locks(loop):
            continue
        entries, assumed, outer = 1, False, by_header.get((loop.function, loop.parent or ""))
        while outer is not None:
            iters = outer.effective_iters()
            assumed |= iters is None
            entries *= report.trip_count if iters is None else iters
            outer = by_header.get((loop.function, outer.parent or ""))
        iters = loop.effective_iters()
        cycles = loop.slack * entries * (report.trip_count if iters is None else iters)
        found.append(Slack(loop, cycles, entries, assumed or iters is None))
    return sorted(found, key=lambda slack: -slack.cycles)


def collect_issues(report: KernelReport) -> None:
    """The warnings that no loop's own lines show."""
    for loop in report.loops:
        if loop.sched != "none" and loop.body_bundles is not None and loop.body_bundles != loop.ii:
            report.issues.append(f"{loop.name}: final II={loop.ii} but the loop body has {loop.body_bundles} bundles")
    unknown = sorted({mnemonic for loop in report.loops for mnemonic in loop.slots.ops.get("?", ())})
    if unknown:
        report.issues.append(f"mnemonics without a slot: {', '.join(unknown)} (python -m artlite.gen_isa_tables)")
    if report.bankless_loads:
        most = ", ".join(f"{demangle_short(function)} {count}" for function, count in report.bankless_loads.most_common(4))
        report.issues.append(
            f"{report.bankless_loads.total()} loads name no data-memory bank (the scheduler guesses their slot; "
            f"__aie_dm_resource_*): {most}{', ...' if len(report.bankless_loads) > 4 else ''}"
        )
    for line in report.diagnostics:  # (a pragma the compiler could not follow)
        dropped = re.match(r"(.+?):(\d+):\d+: warning: ([^;\[]+).*-Wpass-failed", line)
        if dropped:
            report.issues.append(f"{Path(dropped[1]).name}:{dropped[2]}: {dropped[3].strip()}")

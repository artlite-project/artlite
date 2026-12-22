"""The printed report: per function its loops in the order of the code, then the loops with the most slack."""

import textwrap
from collections import Counter

from .costs import CostModel, cycles_text, exits_early
from .demangle import block_label, demangle, demangle_short
from .diagnosis import calls_text, notable_spills, ranked_slack, schedule_notes, spill_text, unpipelined_reason
from .report import KernelReport, LoopReport, fmt_int, loop_name, tree_order
from .slots import SLOTS

RANKED_LOOPS = 10  # (the slack ranking's lines)


def _trip_text(loop: LoopReport) -> str:
    if loop.trip_count is None:
        return "runtime trip"
    if loop.hw_iters is not None and loop.trip_count != loop.hw_iters:
        return f"trip {loop.trip_count} ({loop.hw_iters} + {loop.trip_count - loop.hw_iters} peeled)"
    return f"trip {'<= ' if exits_early(loop) else ''}{loop.trip_count}"


def _head(loop: LoopReport, costs: CostModel) -> str:
    """A loop's first line: its schedule beside its resource bound, its trip count."""
    if loop.num_blocks > 1:
        nested = costs.nested(loop)
        blocks = f"{loop.num_blocks - sum(child.num_blocks for child in nested)} blocks"
        if nested:
            blocks += f" + {len(nested)} inner loop{'s' if len(nested) > 1 else ''}"
        else:
            blocks = f"not pipelined: {blocks}"
        return f"{blocks}, {fmt_int(loop.body_bundles)} bundles, {_trip_text(loop)}"
    slots = loop.slots
    bound = f"bound {slots.bound} ({', '.join(slots.binding)}), " if slots.bound and not loop.callees else ""
    if loop.sched == "none":
        return f"not pipelined, {fmt_int(loop.body_bundles)} bundles, {bound}{_trip_text(loop)}"
    zol = "" if loop.zol else ", no ZOL"
    return f"{loop.sched} II={loop.ii} NS={loop.ns}{zol}, {bound}{_trip_text(loop)}"


def _slots_text(loop: LoopReport) -> str:
    """The busy slots of a one-block loop, with the ops of the resource that holds its II."""
    slots = loop.slots
    text = "slots " + ", ".join(f"{slot} {count}" for slot, count in slots.pressure.items() if slot in SLOTS and count)
    if loop.sched != "none" and slots.bound > 2 and loop.slack * 8 <= slots.bound and len(slots.binding) <= 2:
        text += "".join(f"; {name}: {slots.describe(name)}" for name in slots.binding)
    return text


def _cost_text(loop: LoopReport, costs: CostModel) -> str:
    """Cycles per entry into the loop: P + n*(iteration) + E (a loop of several blocks: n*(iteration)), the iteration
    along its headline path (``costs``): its own bundles, inner loops and calls (left out when a callee's cost is
    unknown); when its paths differ, the shortest and the longest one. "" when an iteration's cost is unknown."""
    found = costs.entry(loop)
    if found is None:
        return ""
    iteration, with_calls = found
    span, iters = iteration.span, loop.effective_iters()

    def total(value: int | None) -> str:  # (an iteration's cycles when the trip count is unknown)
        if value is None:
            return "?"
        return str(value if iters is None else loop.prologue_cycles + iters * value + (loop.epilogue_bundles or 0))

    unit = "cy an iteration" if iters is None else "cy"
    tags = []
    if costs.has_calls(loop) and not with_calls:
        tags.append("without its calls")
    if not iteration.path and loop.branches:
        tags.append("every block counted")
    elif span.min != span.max:
        if span.max is None or span.high is None or span.high < span.max:
            tags.append(f"{'longest ' * (span.low != span.high)}likely path; {total(span.min)}..{total(span.max)} {unit}")
        else:
            tags.append(f"longest path; shortest {total(span.min)} {unit}")
    if loop.prologue_of:
        tags.append(f"({fmt_int(loop.prologue_bundles)}): the epilogue of {loop.prologue_of}")
    terms = iteration.terms()
    body = f"{'n' if iters is None else iters}*{terms[0] if len(terms) == 1 else f"({' + '.join(terms)})"}"
    if loop.ii is not None:
        prologue = fmt_int(loop.prologue_bundles)
        body = f"{f'({prologue})' if loop.prologue_of else prologue} + {body} + {fmt_int(loop.epilogue_bundles)}"
    per = span.cycles()
    bound = "<= " if (per is not None and per.bound) or exits_early(loop) else ""
    value = "" if iters is None else f" = {total(span.high)} cy"
    return f"cost {bound}{body}{value}" + (f" [{'; '.join(tags)}]" if tags else "")


def _print_loop(loop: LoopReport, costs: CostModel) -> None:
    pad = "    " + "  " * (max(loop.depth, 1) - 1)
    name = loop_name(loop)
    label = block_label(loop.block)
    if label != loop.block and loop.header:  # (the shortened name does not find the block in the assembly)
        name = name.replace(label, f"{label} ({loop.header})", 1)
    print(f"{pad}{name}: {_head(loop, costs)}")
    details = [_cost_text(loop, costs)]
    if loop.num_blocks == 1:
        details = ["; ".join(filter(None, [details[0], f"{fmt_int(loop.body_bytes)} B",
                                           "" if loop.callees else _slots_text(loop)]))]
        details += [unpipelined_reason(loop)] if loop.sched == "none" else schedule_notes(loop)
    if loop.callees:
        details.append(f"calls: {calls_text(loop, costs)}")
    if notable_spills(loop):
        details.append(f"⚠ spill code: {spill_text(loop)}")
    for line in filter(None, details):
        print(f"{pad}  {line}")


def _overview(report: KernelReport) -> str:
    kinds = Counter("of several blocks" if loop.num_blocks > 1 else "unpipelined" if loop.sched == "none" else loop.sched
                    for loop in report.loops)
    order = ("post-RA", "pre-RA", "unpipelined", "of several blocks")
    loops = ", ".join(f"{kinds[kind]} {kind}" for kind in order if kinds[kind])
    code = sum(block.bytes for blocks in report.layout.values() for block in blocks)
    return f"{len(report.functions)} functions, {code} B; {len(report.loops)} loops" + (f": {loops}" if loops else "")


def _function_names(functions: list[str]) -> dict[str, str]:
    names = {function: demangle_short(function) for function in functions}
    count = Counter(names.values())
    return {function: demangle(function) if count[name] > 1 else name  # (overloads: with their parameters)
            for function, name in names.items()}


def _print_slack(report: KernelReport) -> None:
    ranked = ranked_slack(report)
    if not ranked:
        return
    assumed = f"; ~: a trip count unknown, taken as {report.trip_count}" if any(s.assumed for s in ranked) else ""
    print(f"\n  Cycles above the resource bound per call of the function{assumed}:")
    for slack in ranked[:RANKED_LOOPS]:
        loop = slack.loop
        ii = f"II {loop.ii}" if loop.sched != "none" else f"{loop.ii} bundles, not pipelined"
        times = f", entered {slack.entries}x" if slack.entries > 1 else ""
        print(f"  {'~' if slack.assumed else ' '}{slack.cycles:6}  {demangle_short(loop.function)}: {loop_name(loop)} "
              f"({ii}, bound {loop.slots.bound}{times})")


def print_report(report: KernelReport) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {report.source.absolute()}  (+ .s, .annotated.s, .yaml)")
    if not report.returncode and not report.parse_error:
        print(f"  {_overview(report)}")

    names = _function_names(report.functions)
    costs = CostModel(report)
    loops_of: dict[str, list[LoopReport]] = {}
    for loop in [*report.loops, *report.unattributed_loops]:
        loops_of.setdefault(loop.function, []).append(loop)
    straight = []
    for function in report.functions:
        code = sum(block.bytes for block in report.layout.get(function, []))
        cycles = costs.call(function)
        if function not in loops_of:
            straight.append(f"{names[function]} {f'{cycles_text(cycles)} / ' if cycles is not None else ''}{code} B")
            continue
        call = cycles_text(cycles) if cycles is not None else f"? ({costs.unknown(function)})"
        print(f"\n  {names[function]}, stack {fmt_int(report.stack_bytes.get(function))} B, code {code} B, call {call}")
        for loop in tree_order([loop for loop in loops_of[function] if loop.header], by_layout=True):
            _print_loop(loop, costs)
        for loop in loops_of[function]:
            if not loop.header:
                print(f"    loop @{loop.source_ref}: the compiler's remark matches no loop of the final code")
    if straight:
        print("\n" + textwrap.fill(f"No loops: {', '.join(straight)}", width=120, initial_indent="  ",
                                   subsequent_indent="    ", break_on_hyphens=False))
    _print_slack(report)
    if report.issues:
        print()
    for issue in dict.fromkeys(report.issues):
        print(f"  ⚠ {issue}")
    print("=" * 60)

"""Matching the pre-RA pipeliner's remarks with the final code's loops, and the loops' assembly facts."""

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from .asm import AsmFunction, AsmLoop, asm_loops, parse_assembly, pipeliner_order, successors, zol_iterations
from .demangle import demangle_all
from .report import FlowBlock, KernelReport, LoopReport, SourceLoop
from .statements import Chain, Sources, enclosing_statement, locate, read_statements


def _place_final_remarks(
    function: AsmFunction,
    loops: dict[int, AsmLoop],
    remarks: list[LoopReport],
    schedules: Mapping[int, tuple[int, int]],
) -> tuple[dict[int, LoopReport], list[LoopReport]]:
    """Final remarks per loop header: first the header block the asm printer gives the remark's IR name, II and NS
    (``schedules``, per header), then the loop of the remark's IR block name, in layout order."""
    placed: dict[int, LoopReport] = {}
    leftover = []
    headers = sorted(loops, key=lambda header: (loops[header].blocks != [loops[header].index], loops[header].index))
    pending = []
    for remark in remarks:
        header = next((header for header in headers if header not in placed
                       and schedules.get(header) == (remark.ii, remark.ns)
                       and function.blocks[loops[header].index].name == remark.block), None)
        if header is None:
            pending.append(remark)
        else:
            placed[header] = remark
    for remark in pending:  # (in layout order)
        if remark.block:
            options = [
                header
                for header in headers
                if header not in placed and function.blocks[loops[header].index].name == remark.block
            ]
        else:
            options = [header for header in headers if header not in placed and header == remark.mbb]
        if options:
            placed[options[0]] = remark
        else:
            leftover.append(remark)
    return placed, leftover


def _agreement(function: AsmFunction, loop: AsmLoop, remark: SourceLoop) -> int:
    """How well a remark describes a final loop: negative when it names another block or says otherwise whether the loop
    is one block (a rejection as several blocks gives their number), else 1 and a point per detail they share."""
    count = len(loop.blocks)
    if remark.search_block and remark.search_block != function.blocks[loop.index].name:
        return -1
    if (remark.num_blocks is None) != (count == 1):
        return -1
    chains = (chain for index in loop.own for chain in function.blocks[index].locs)
    inside = any(file == remark.file and remark.line <= line <= (remark.end_line or remark.line)
                 for chain in chains for file, line in chain)
    return 1 + 2 * bool(remark.search_block) + (remark.num_blocks == count) + inside


def _match_source_loops(
    function: AsmFunction, loops: dict[int, AsmLoop], remarks: list[SourceLoop]
) -> dict[int, SourceLoop]:
    """The pre-RA remarks' loop of each final loop (by header number).

    The pipeliner visits every loop once and in a fixed order (``pipeliner_order``), and the later passes neither drop
    nor add one, so the k-th remark is the k-th loop's. When they do not agree on that, the best alignment that keeps
    both orders decides, and the loops and remarks it leaves out stay unmatched."""
    order = pipeliner_order(function, loops)
    scores = [[_agreement(function, loops[header], remark) for remark in remarks] for header in order]
    if len(order) == len(remarks) and all(scores[index][index] > 0 for index in range(len(order))):
        return dict(zip(order, remarks))
    best = [[0] * (len(remarks) + 1) for _ in range(len(order) + 1)]  # of the first i loops and j remarks
    for i, row in enumerate(scores, 1):
        for j, score in enumerate(row, 1):
            best[i][j] = max(best[i - 1][j], best[i][j - 1], best[i - 1][j - 1] + score)
    matched: dict[int, SourceLoop] = {}
    i, j = len(order), len(remarks)
    while i and j:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            matched[order[i]] = remarks[j]
    return matched


def _chains(function: AsmFunction, blocks: Sequence[int]) -> list[Chain]:
    return [chain for index in blocks for chain in function.blocks[index].locs]


def _move_outer_loops(
    function: AsmFunction, loops: dict[int, AsmLoop], matched: dict[int, SourceLoop], *, sources: Sources
) -> None:
    """The compiler reports an outer loop at the location of the loop that starts its body when its preheader's branch
    has that one's: such a loop gets the statement around its inner loops that its own code is in."""
    for header in sorted(matched, key=lambda header: -loops[header].depth):  # inner loops first
        remark = matched[header]
        inner = [(matched[other], _chains(function, loops[other].blocks))
                 for other in sorted(_descendants(loops, header)) if other in matched]
        if (remark.path, remark.line, remark.column) not in {(loop.path, loop.line, loop.column) for loop, _ in inner}:
            continue
        found = enclosing_statement(_chains(function, loops[header].own), inner, sources=sources)
        if found is None:
            del matched[header]
        else:
            locate(remark, found[1], path=found[0], sources=sources)


def _descendants(loops: dict[int, AsmLoop], header: int) -> set[int]:
    out: set[int] = set()
    pending = list(loops[header].children)
    while pending:
        child = pending.pop()
        if child not in out:
            out.add(child)
            pending.extend(loops[child].children)
    return out


def _call_site(chains: list[Chain], loop: SourceLoop, file: str) -> str:
    """Where an inlined helper's loop is called in the measured file: the most frequent frame of that file after the
    frame in the loop's statement ("kernel.cc:L"), "" when none (a loop of the function itself)."""
    sites: Counter[int] = Counter()
    for chain in chains:
        for index, (name, line) in enumerate(chain):
            if name == loop.file and loop.line <= line <= (loop.end_line or loop.line):
                site = next((number for other, number in chain[index + 1 :] if other == file), None)
                if site is not None:
                    sites[site] += 1
                break
    return f"{file}:{sites.most_common(1)[0][0]}" if sites else ""


def _attribute(loop: LoopReport, source_loop: SourceLoop, *, source: Path) -> None:
    """Copy a source loop's location and pre-RA findings to its final loop."""
    loop.kernel_line = source_loop.line if source_loop.file == source.name else None
    loop.source_ref = source_loop.ref
    loop.search_ii = source_loop.search_ii
    loop.prereject_reasons = list(source_loop.reasons)
    loop.early_exit = source_loop.exits
    loop.min_count = source_loop.min_count


def enrich_from_assembly(report: KernelReport) -> None:
    """Replace the remark loops by the final code's loop tree and add what the assembly shows."""
    assert report.annotated_assembly is not None
    functions = parse_assembly(report.annotated_assembly.read_text(errors="replace"))
    report.functions = [name for name, function in functions.items() if function.blocks]
    demangle_all([*functions, *(n for f in functions.values() for b in f.blocks for n in (b.name, *b.calls)),
                  *(n for loop in report.loops for n in (loop.function, loop.block))])
    sources = Sources(report.source)
    for loops in report.source_loops.values():
        read_statements(loops, sources=sources)

    remarks: dict[str, list[LoopReport]] = {}
    for loop in report.loops:
        remarks.setdefault(loop.function, []).append(loop)
    out: list[LoopReport] = []
    unattributed: list[SourceLoop] = []
    for name in report.functions:
        function = functions[name]
        loops = asm_loops(function)
        layout = report.layout.get(name, [])
        paired = len(layout) == len(function.blocks) and all(
            info.name == block.name for info, block in zip(layout, function.blocks)
        )
        schedules = {header: layout[loop.index].schedule for header, loop in loops.items()
                     if paired and layout[loop.index].schedule is not None}
        placed, leftover = _place_final_remarks(function, loops, remarks.get(name, []), schedules)
        iterations = zol_iterations(function, loops)
        source_loops = report.source_loops.get(name, [])
        matched = _match_source_loops(function, loops, source_loops)
        _move_outer_loops(function, loops, matched, sources=sources)
        for header, asm_loop in sorted(loops.items(), key=lambda item: item[1].index):
            block = function.blocks[asm_loop.index]
            loop = placed.get(header) or LoopReport(function=name, block=block.name or f"<{block.ref}>")
            loop.mbb = header
            loop.header = block.ref
            loop.depth = max(asm_loop.depth, 1)
            loop.parent = function.blocks[loops[asm_loop.parent].index].ref if asm_loop.parent in loops else None
            loop.inner = [function.blocks[loops[child].index].ref for child in asm_loop.children]
            loop.num_blocks = len(asm_loop.blocks)
            own = [function.blocks[index] for index in asm_loop.own]
            if paired:
                loop.body_bundles = sum(layout[index].bundles for index in asm_loop.own)
                loop.body_bytes = sum(layout[index].bytes for index in asm_loop.own)
            else:
                loop.body_bundles = sum(len(own_block.bundles) for own_block in own)
            if loop.sched == "none" and loop.num_blocks == 1:
                loop.ii = loop.body_bundles  # (the final remark's II leaves out the bundles added after scheduling)
            loop.zol = block.label in function.loop_starts
            if header in iterations:
                loop.hw_iters = iterations[header]
                loop.zol = True
            loop.loop_spills = sum(own_block.spills for own_block in own)
            loop.loop_reloads = sum(own_block.reloads for own_block in own)
            loop.spill_bytes = sum(own_block.spill_bytes for own_block in own)
            loop.reload_bytes = sum(own_block.reload_bytes for own_block in own)
            loop.asm_body = [slots for own_block in own for _, slots in own_block.bundles]
            loop.callees = [call for own_block in own for call in own_block.calls]
            loop.branches = any(target != block.label for own_block in own for target in own_block.jumps)
            if header in matched:
                _attribute(loop, matched[header], source=report.source)
                loop.call_site = _call_site(_chains(function, asm_loop.own), matched[header], report.source.name)
            out.append(loop)
        report.issues += [f"{loop.name}: its final remark (II {loop.ii}) matches no loop of the assembly" for loop in leftover]
        succs = successors(function, loops)
        report.flow[name] = [
            FlowBlock(block.ref, layout[index].bundles if paired else len(block.bundles), list(block.calls),
                      succs[index], function.blocks[loops[block.loop].index].ref if block.loop in loops else None)
            for index, block in enumerate(function.blocks)
        ]
        in_loops = {index for asm_loop in loops.values() for index in asm_loop.blocks}
        outside = [index for index in range(len(function.blocks)) if index not in in_loops]
        report.outside_loops[name] = (
            sum(layout[index].bundles if paired else len(function.blocks[index].bundles) for index in outside),
            [call for index in outside for call in function.blocks[index].calls],
            any(function.blocks[index].jumps for index in outside),
        )
        taken = set(map(id, matched.values()))
        unattributed.extend(loop for loop in source_loops if id(loop) not in taken)
    report.loops = out
    report.unattributed_loops = []
    for source_loop in unattributed:
        loop = LoopReport(function=source_loop.function)
        _attribute(loop, source_loop, source=report.source)
        report.unattributed_loops.append(loop)

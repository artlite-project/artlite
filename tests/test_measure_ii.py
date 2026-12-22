"""artlite.measure_ii: names, loops and their source lines, costs (compiles with Peano, no NPU)."""

import contextlib
import io
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from artlite.cxx_scan import loop_statements, tokenize
from artlite.measure_ii import Cycles, KernelReport, LoopReport, SourceLoop, call_cycles, loop_cycles, measure
from artlite.measure_ii.asm import (
    asm_loops,
    inlining_chain,
    parse_assembly,
    pipeliner_order,
    successors,
    zol_iterations,
)
from artlite.measure_ii.compilation import resolve_clang_cmd
from artlite.measure_ii.costs import CostModel
from artlite.measure_ii.demangle import demangle_short, function_name
from artlite.measure_ii.diagnosis import ranked_slack, schedule_notes, unpipelined_reason
from artlite.measure_ii.match import _match_source_loops
from artlite.measure_ii.remarks import LLVMLoader, read_remarks
from artlite.measure_ii.statements import Sources, enclosing_statement, read_statements
from artlite.measure_ii.trips import parse_source_trip, template_arguments

KERNEL = """#include "operators.h"

#define WS(T, off) ((T *)((uint8_t *)ws + (off)))

namespace {

__attribute__((noinline)) void sink(float *__restrict y)
{
    aie::store_v(y, aie::zeros<float, 16>());
}

// two instantiations: a loop over h around a loop over b
template <int N>
__attribute__((noinline)) void scale(const float *__restrict x, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int h = 0; h < 2; h++) {  // loop h
        AIE_LOOP_NO_UNROLL
        for (int b = 0; b < N; b++)  // loop b
            aie::store_v(y + 16 * b, aie::add(aie::load_v<16>(x + 16 * b), aie::load_v<16>(y + 16 * b)));
        x += 16 * N;
    }
}

// a branch around a call: a loop of several blocks
__attribute__((noinline)) void masked(const int *__restrict m, float *__restrict y, int n)
{
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < n; i++) {  // loop i
        if (m[i])
            sink(y + 16 * i);
    }
}

// an early exit around a call: the header's trip count is a maximum
__attribute__((noinline)) void until(const int *__restrict m, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 6; i++) {  // loop u
        if (m[i] < 0)
            break;
        sink(y + 16 * i);
    }
}

// the outer loop's remark has the location of the inner loop that starts its body
__attribute__((noinline)) void inv(int32_t *__restrict ws, float *__restrict out, int hilo)
{
    const float *__restrict s = WS(float, 27200);
    float *__restrict tmp = WS(float, 26176);  // (free between phases)
    AIE_LOOP_NO_UNROLL
    for (int h = 0; h < 2; h++) {
        aie::accum<accfloat, 16> ms(al::mulff<16>(aie::load_v<16>(s + 16 * h), aie::broadcast<float, 16>(0.000390625f)));
        ms = aie::add(ms, aie::accum<accfloat, 16>(aie::broadcast<float, 16>(9.999999974752427e-07f)));
        aie::store_v(tmp + 16 * h, aie::invsqrt(ms.template to_vector<float>()));
    }
    AIE_LOOP_NO_UNROLL
    for (int sg = 0; sg < 4; sg++) {  // loop sg
        aie::vector<float, 64> r;
        for (int j = 0; j < 8; j++)  // loop j
            r.insert(j, aie::broadcast<float, 8>(tmp[8 * sg + j]));
        if (hilo) {
            bfloat16 *__restrict o = (bfloat16 *)out;
            const aie::vector<bfloat16, 64> h = aie::accum<accfloat, 64>(r).template to_vector<bfloat16>();
            aie::store_v(o + 64 * sg, h);
            aie::store_v(o + 256 + 64 * sg, aie::accum<accfloat, 64>(aie::sub(r, aie::accum<accfloat, 64>(h).template to_vector<float>())).template to_vector<bfloat16>());
        } else {
            aie::store_v(out + 64 * sg, r);
        }
    }
}

// a loop bounded by a template parameter around a hardware loop (no ZOL: the trip count from the source)
template <int N>
__attribute__((noinline)) void tiles(const float *__restrict x, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int c = 0; c < N; c += 2) {  // loop c
        AIE_LOOP_NO_UNROLL
        for (int b = 0; b < 4; b++)
            aie::store_v(y + 16 * b, aie::load_v<16>(x + 16 * b));
        x += 64;
        y += 64;
    }
}

// a loop of an inlined helper inside its caller's loop (the helper's statement is outside the caller's)
[[clang::always_inline]] inline void rows(const float *__restrict x, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int t = 0; t < 4; t++) {  // loop t
        aie::store_v(y, aie::add(aie::load_v<16>(x), aie::load_v<16>(y)));
        x += 16;
        y += 16;
    }
}

__attribute__((noinline)) void caller(const float *__restrict x, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int p = 0; p < 3; p++)  // loop p
        rows(x + 64 * p, y + 64 * p);
}

// kernel_lib.h's loops inlined into an if-chain: the loops' code comes from deeper headers (aie_api), the statement
// and the call site from the inlining chains of the .loc directives
__attribute__((noinline)) void init(float *__restrict y, const float *__restrict x, int k)
{
    if (k == 0) {
        al::copy<512, 16>(y, x);  // copy 0
    } else if (k == 1) {
        al::copy<192, 16>(y + 512, x);  // copy 1
    } else {
        al::copy<256, 16>(y + 1024, x);  // copy 2
    }
}

// consecutive loops: the block between them is the first one's epilogue and the second one's prologue
__attribute__((noinline)) void two(const float *__restrict x, float *__restrict y, float *__restrict z)
{
    AIE_PREPARE_FOR_POSTPIPELINING
    for (int b = 0; b < 16; b++)  // loop first
        aie::store_v(y + 16 * b, aie::add(aie::load_v<16>(x + 16 * b), aie::load_v<16>(y + 16 * b)));
    AIE_PREPARE_FOR_POSTPIPELINING
    for (int b = 0; b < 16; b++)  // loop second
        aie::store_v(z + 16 * b, aie::sub(aie::load_v<16>(x + 16 * b), aie::load_v<16>(z + 16 * b)));
}

// a rare branch with a call on it: the likely path skips it; an unmarked if / else: the longest path takes one side
__attribute__((noinline)) void rare(const int *__restrict m, const float *__restrict x, float *__restrict y)
{
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 8; i++) {  // loop rare
        if (m[i]) [[unlikely]]
            scale<8>(x, y);
        sink(y + 16 * i);
    }
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 8; i++) {  // loop often
        if (m[i])
            scale<8>(x, y);
        else
            scale<4>(x, y);
    }
}

// a call's paths: the likely one returns early
__attribute__((noinline)) void pick(const float *__restrict x, float *__restrict y, int k)
{
    if (k > 3) [[unlikely]]
        scale<8>(x, y);
    sink(y);
}

// a loop of run-time length: with a minimum trip count its stages overlap
template <int MIN>
__attribute__((noinline)) void length(const float *__restrict x, float *__restrict y, int n)
{
    if constexpr (MIN > 1) {
        AIE_LOOP_MIN_ITERATION_COUNT(4)
        for (int i = 0; i < n; i++)  // loop hint
            aie::store_v(y + 16 * i, aie::add(aie::load_v<16>(x + 16 * i), aie::load_v<16>(y + 16 * i)));
    } else {
        for (int i = 0; i < n; i++)  // loop no hint
            aie::store_v(y + 16 * i, aie::add(aie::load_v<16>(x + 16 * i), aie::load_v<16>(y + 16 * i)));
    }
}

// a call through a pointer
__attribute__((noinline)) void through(void (*f)(int), int n)
{
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < n; i++)  // loop through
        f(i);
}

}  // namespace

extern "C" {

void straight(float *__restrict y)
{
    aie::store_v(y, aie::zeros<float, 16>());
}

void entry(const float *__restrict x, float *__restrict y, const int *__restrict m, int n, int32_t *__restrict ws,
           void (*f)(int))
{
    scale<4>(x, y);
    scale<8>(x, y);
    masked(m, y, n);
    until(m, y);
    inv(ws, y, n);
    tiles<6>(x, y);
    caller(x, y);
    init(y, x, n);
    two(x, y, y + 256);
    rare(m, x, y);
    pick(x, y, n);
    length<1>(x, y, n);
    length<4>(x, y, n);
    through(f, n);
    AIE_LOOP_NO_UNROLL
    for (int k = 0; k < 32; k += 2)  // loop k
        aie::store_v(y + 16 * k, aie::load_v<16>(x + 16 * k));
}
}
"""


def _line(marker: str) -> int:
    return next(number for number, text in enumerate(KERNEL.splitlines(), 1) if text.endswith(f"// {marker}"))


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> tuple[KernelReport, str]:
    """The report of KERNEL and its printout."""
    source = tmp_path_factory.mktemp("measure_ii") / "kernel.cc"
    source.write_text(KERNEL)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        report = measure(source, verbose=True)
    assert report.returncode == 0, report.diagnostics
    return report, printed.getvalue()


def _loops(report: KernelReport, name: str) -> list[LoopReport]:
    return [loop for loop in report.loops if demangle_short(loop.function) == name]


def _printed_loop(printed: str, head: str) -> list[str]:
    """The printed lines of the loop whose first line contains head: it and its detail lines."""
    lines = printed.splitlines()
    start = next(index for index, line in enumerate(lines) if head in line)
    indent = len(lines[start]) - len(lines[start].lstrip())
    rest = []
    for line in lines[start + 1 :]:
        if len(line) - len(line.lstrip()) <= indent or not line.strip():
            break
        rest.append(line.strip())
    return [lines[start].strip(), *rest]


def test_function_names(measured: tuple[KernelReport, str]) -> None:
    """Anonymous-namespace functions are demangled; template arguments tell instantiations apart."""
    _, printed = measured
    headers = {line.split(", stack")[0].strip() for line in printed.splitlines() if ", stack" in line}
    assert headers == {"scale<4>", "scale<8>", "masked", "until", "inv", "tiles<6>", "caller", "init",
                       "two", "rare", "length<1>", "length<4>", "through", "entry"}, headers
    paragraph = printed[printed.index("  No loops: ") :].split("\n\n")[0]
    names = re.findall(r"([\w<>]+) (?:\d+ cy|<= )", paragraph)
    assert set(names) == {"sink", "pick", "straight"}, paragraph


def test_nested_loops(measured: tuple[KernelReport, str]) -> None:
    """The outer loop of several blocks is listed, the inner loop has its own line and trip count; the
    outer loop's cost adds the inner loop's iterations (its prologue and epilogue are the outer loop's own)."""
    report, _ = measured
    costs = CostModel(report)
    for n in (4, 8):
        loops = {loop.kernel_line: loop for loop in _loops(report, f"scale<{n}>")}
        assert set(loops) == {_line("loop h"), _line("loop b")}, loops
        outer, inner = loops[_line("loop h")], loops[_line("loop b")]
        assert outer.num_blocks > 1 and outer.sched == "none" and outer.depth == 1
        assert inner.depth == 2 and inner.parent == outer.header and inner.header in outer.inner
        assert inner.trip_count == n and inner.ii is not None and inner.hw_iters is not None
        cycles = costs.steady(outer, calls=True)
        assert cycles.min == cycles.max == 2 * (outer.body_bundles + inner.hw_iters * inner.ii)


def test_multi_block_loop(measured: tuple[KernelReport, str]) -> None:
    """A loop with a branch has no final scheduling remark: it is found in the assembly. Its call is
    listed under it, with the callee's cycles."""
    report, printed = measured
    (loop,) = _loops(report, "masked")
    assert loop.kernel_line == _line("loop i")
    assert loop.num_blocks > 1 and loop.sched == "none" and loop.zol is False and loop.branches
    assert [demangle_short(callee) for callee in loop.callees] == ["sink"]
    lines = _printed_loop(printed, f"@kernel.cc:{_line('loop i')}:")
    assert re.fullmatch(r"calls: sink \(\d+ cy\)", lines[-1]), lines


def test_early_exit_and_calls(measured: tuple[KernelReport, str]) -> None:
    """A break makes the for-header's trip count a maximum; the cost includes the calls."""
    report, printed = measured
    (loop,) = _loops(report, "until")
    assert loop.kernel_line == _line("loop u") and loop.early_exit and loop.source_trip == 6
    head, cost, calls = _printed_loop(printed, f"@kernel.cc:{_line('loop u')}:")
    assert head.endswith("trip <= 6") and cost.startswith("cost <= 6*(") and "without its calls" not in cost, (head, cost)
    assert calls.startswith("calls: sink (")


def test_merged_location(measured: tuple[KernelReport, str]) -> None:
    """Both loops of inv report the inner loop's location: the outer one gets a separate statement."""
    report, printed = measured
    loops = {loop.kernel_line: loop for loop in _loops(report, "inv")}
    outer, inner = loops[_line("loop sg")], loops[_line("loop j")]
    assert outer.source_trip == 4 and inner.source_trip == 8
    assert inner.parent == outer.header and outer.num_blocks > inner.num_blocks > 1
    assert "matches no loop" not in printed and "@?" not in printed


def test_plain_loop(measured: tuple[KernelReport, str]) -> None:
    """A loop of the entry function; a one-block loop's resource bound (the busiest slot or shared port) is
    printed beside its II, the slots with its cost."""
    report, printed = measured
    (loop,) = _loops(report, "entry")
    assert loop.kernel_line == _line("loop k") and loop.trip_count == 16
    assert f"@kernel.cc:{_line('loop k')}: " in printed
    assert not report.unattributed_loops and "@?" not in printed
    assert all(loop.kernel_line is not None or loop.call_site for loop in report.loops)
    head, cost, *_ = _printed_loop(printed, f"@kernel.cc:{_line('loop k')}: ")
    assert re.search(rf": \S+ II={loop.ii} NS={loop.ns}, bound {loop.slots.bound} \(.+\), trip 16", head), head
    assert re.search(rf" = \d+ cy; {loop.body_bytes} B; slots \w+ \d+, ", cost), cost


def test_inlined_header_loops(measured: tuple[KernelReport, str]) -> None:
    """A header's helper loops inlined into an if-chain: each is the helper's statement, called at its line."""
    report, printed = measured
    loops = _loops(report, "init")
    assert len(loops) == 3, loops
    assert {loop.source_ref for loop in loops} == {loops[0].source_ref} and loops[0].source_ref.startswith(
        "kernel_lib.h:"
    )
    assert {loop.call_site for loop in loops} == {f"kernel.cc:{_line(f'copy {k}')}" for k in range(3)}
    for loop in loops:
        assert f"@{loop.source_ref} via {loop.call_site}: " in printed


def test_shared_block(measured: tuple[KernelReport, str]) -> None:
    """The block between consecutive loops is the first one's epilogue and the second one's prologue: it counts
    in the first one's cost only, the second one prints it in parentheses."""
    report, printed = measured
    loops = {loop.kernel_line: loop for loop in _loops(report, "two")}
    first, second = loops[_line("loop first")], loops[_line("loop second")]
    assert first.sched != "none" and second.sched != "none"
    assert second.prologue_block == first.epilogue_block and second.prologue_bundles == first.epilogue_bundles
    assert second.prologue_of == f"{first.block} @kernel.cc:{_line('loop first')}"
    assert second.prologue_cycles == 0 and first.prologue_cycles == first.prologue_bundles
    iters = second.effective_iters()
    assert iters is not None and second.ii is not None
    cycles = iters * second.ii + (second.epilogue_bundles or 0)
    assert loop_cycles(report, second) == Cycles(cycles, False, cycles, cycles)
    lines = _printed_loop(printed, f"@kernel.cc:{_line('loop second')}: ")
    assert lines[1].startswith(f"cost ({second.prologue_bundles}) + ")
    assert f"[({second.prologue_bundles}): the epilogue of {second.prologue_of}]" in lines[1]


def test_paths(measured: tuple[KernelReport, str]) -> None:
    """A loop of several blocks costs its paths: a branch marked [[unlikely]] leaves the likely path (the headline,
    exact) below the longest; an unmarked if / else costs its longest path (an upper bound, below every block counted)
    with its shortest path beside it. A call costs its function's paths; call_cycles takes the printed name."""
    report, printed = measured
    loops = {loop.kernel_line: loop for loop in _loops(report, "rare")}
    rare, often = loops[_line("loop rare")], loops[_line("loop often")]
    costs = CostModel(report)
    symbols = ("_ZN12_GLOBAL__N_15scaleILi4EEEvPKfPf", "_ZN12_GLOBAL__N_15scaleILi8EEEvPKfPf", "_ZN12_GLOBAL__N_14sinkEPf")
    scale4, scale8, sink = (costs.call(symbol) for symbol in symbols)
    assert scale4 and scale8 and sink and scale4.value < scale8.value

    cycles = loop_cycles(report, rare)
    assert cycles is not None and not cycles.bound and cycles.likely
    assert cycles.value == cycles.min and cycles.max is not None
    assert cycles.max - cycles.value >= 8 * scale8.value  # (the rare call, every iteration)
    cost = _printed_loop(printed, f"@kernel.cc:{_line('loop rare')}:")[1]
    assert cost.startswith("cost 8*(") and cost.endswith(f" = {cycles.value} cy [likely path; {cycles.min}..{cycles.max} cy]")

    cycles = loop_cycles(report, often)
    assert cycles is not None and cycles.bound and not cycles.likely and cycles.min is not None
    assert abs(cycles.value - cycles.min - 8 * (scale8.value - scale4.value)) < 8 * 16  # (and the sides' bundles)
    assert cycles.value < 8 * (often.body_bundles + scale4.value + scale8.value)  # (every block, both calls)
    cost = _printed_loop(printed, f"@kernel.cc:{_line('loop often')}:")[1]
    assert cost.startswith("cost <= 8*(") and cost.endswith(f"[longest path; shortest {cycles.min} cy]"), cost

    pick = call_cycles(report, "pick")
    assert pick == call_cycles(report, "_ZN12_GLOBAL__N_14pickEPKfPfi") and pick is not None
    assert not pick.bound and pick.likely and pick.max is not None and pick.max - pick.value >= scale8.value
    assert call_cycles(report, "scale<8>") == scale8 and call_cycles(report, "scale") is None
    assert f"pick {pick.value} cy likely (paths {pick.min}..{pick.max}) / " in " ".join(printed.split())


def _instructions(path: Path) -> list[str]:
    """The instructions of an assembly file, local labels as L."""
    out = []
    for line in path.read_text().splitlines():
        code = line.split("//")[0].strip()
        while (label := re.match(r"^(?:\.L\w+|[\w.$]+):\s*(.*)$", code)) is not None:
            code = label.group(1).strip()
        if code and not code.startswith("."):
            out.append(re.sub(r"\.L\w+", "L", code))
    return out


def test_same_code(measured: tuple[KernelReport, str], tmp_path: Path) -> None:
    """The remarks, line tables and address map change no instruction: the measured assembly and the one written for
    reading have a plain compile's."""
    report, _ = measured
    assert report.clean_assembly is not None and report.annotated_assembly is not None
    assert ".llvm_bb_addr_map" in report.annotated_assembly.read_text()
    text = report.clean_assembly.read_text()
    assert not re.search(r"\.llvm_bb_addr_map|\.debug_|\.loc\s|\.Ltmp", text)
    plain = tmp_path / "plain.s"
    subprocess.run([*resolve_clang_cmd(None), "-S", str(report.source), "-o", str(plain)], check=True)
    assert _instructions(plain) == _instructions(report.clean_assembly) == _instructions(report.annotated_assembly)


def test_minimum_trip_count(measured: tuple[KernelReport, str]) -> None:
    """A loop of run-time length has no overlapping stages without a minimum trip count, and the report says so."""
    report, printed = measured
    (without,), (hint,) = _loops(report, "length<1>"), _loops(report, "length<4>")
    assert without.zol and hint.zol and without.trip_count is None and hint.trip_count is None
    assert not without.min_count and hint.min_count
    assert hint.sched != "none" and hint.ns > 1 and (without.sched == "none" or without.ns == 1)
    text = "no minimum trip count known (AIE_LOOP_MIN_ITERATION_COUNT)"
    assert any(text in line for line in _printed_loop(printed, f"@kernel.cc:{_line('loop no hint')}: "))
    assert not any(text in line for line in _printed_loop(printed, f"@kernel.cc:{_line('loop hint')}: "))


def test_indirect_call(measured: tuple[KernelReport, str]) -> None:
    """A call through a pointer register names no function: its cost is unknown, and so is its caller's."""
    report, printed = measured
    (loop,) = _loops(report, "through")
    assert len(loop.callees) == 1 and re.fullmatch(r"\*p\d", loop.callees[0]), loop.callees
    lines = _printed_loop(printed, f"@kernel.cc:{_line('loop through')}: ")
    assert f"calls: {loop.callees[0]} (indirect call)" in lines and "[without its calls]" in lines[1], lines


def test_slack_ranking(measured: tuple[KernelReport, str]) -> None:
    """The loops above their resource bound, by the cycles it costs in one call of their function: the trip counts of
    the loop and of the loops around it, an unknown one taken as the report's trip_count."""
    report, printed = measured
    ranked = ranked_slack(report)
    assert [slack.cycles for slack in ranked] == sorted((slack.cycles for slack in ranked), reverse=True)
    by_loop = {id(slack.loop): slack for slack in ranked}
    for loop in _loops(report, "scale<8>"):
        if loop.num_blocks == 1 and loop.slack:
            slack = by_loop[id(loop)]
            assert (slack.entries, slack.assumed) == (2, False)
            assert slack.cycles == 2 * loop.slack * (loop.effective_iters() or 0)
    for loop in _loops(report, "length<1>"):
        assert loop.slack and by_loop[id(loop)].assumed
        assert by_loop[id(loop)].cycles == loop.slack * report.trip_count
    assert "Cycles above the resource bound" in printed


def test_schedules_on_headers(measured: tuple[KernelReport, str]) -> None:
    """The asm printer reports each scheduled loop's II and NS on its header block, where its final remark goes."""
    report, _ = measured
    scheduled = sorted((function, info.name, info.schedule) for function, blocks in report.layout.items()
                       for info in blocks if info.schedule is not None)
    placed = sorted((loop.function, loop.block, (loop.ii, loop.ns)) for loop in report.loops
                    if loop.sched_block is not None)
    assert scheduled and placed == scheduled


def test_template_and_inlined_loops(measured: tuple[KernelReport, str]) -> None:
    """A for-header bounded by a template parameter takes the instance's argument (tiles<6>: 3 iterations); the
    loop around an inlined helper's loop is still its caller's statement (the nesting check spans one function)."""
    report, _ = measured
    (outer_c, _) = sorted(_loops(report, "tiles<6>"), key=lambda loop: loop.depth)
    assert outer_c.kernel_line == _line("loop c") and outer_c.trip_count == 3
    loops = {loop.kernel_line: loop for loop in _loops(report, "caller")}
    assert set(loops) == {_line("loop p"), _line("loop t")}
    assert loops[_line("loop p")].trip_count == 3 and loops[_line("loop t")].depth == 2


def test_names_and_trips_offline(tmp_path: Path) -> None:
    assert function_name("void (anonymous namespace)::srec<32, 4>(unsigned char const*, float*)") == "srec<32, 4>"
    assert function_name("(anonymous namespace)::record(int*, int, int)") == "record"
    assert function_name("aie::vector_elem_ref<float, 32u>::operator float() const (.exit)") == (
        "aie::vector_elem_ref<float, 32u>::operator float.exit"
    )
    assert yaml.load("LoopID: 0_1\nLine: 12\n", Loader=LLVMLoader) == {"LoopID": "0_1", "Line": 12}
    source = tmp_path / "trip.cc"
    source.write_text("for (unsigned j = 0; j < 8; j += 2) {}\nfor (int i = s + 1; i < 32; i++) {}\n")
    assert parse_source_trip(source, 1) == 4
    assert parse_source_trip(source, 2) is None
    source.write_text("for (int jb = 0; jb < 4; jb++, up += 4) {}\nfor (int o = 0; o < 6; o += 2, pp += 4, y += 64 * (8 + 1)) {}\n")
    assert parse_source_trip(source, 1) == 4  # (running pointers stepped beside the counter)
    assert parse_source_trip(source, 2) == 3
    source.write_text("template <int N, typename T, unsigned M = 2>\nvoid f(T *p) {\n"
                      "    for (int c = 0; c < N; c += M) {}\n}\n")
    args = template_arguments(source, 3, "_Z1fILi8EfLj4EEvPT0_")  # (f<8, float, 4u>)
    assert args == {"N": "8", "M": "4u"}
    assert parse_source_trip(source, 3, args) == 2
    # a template helper inlined into f<3>: its calls' arguments there (f's own parameters substituted), not f's
    source.write_text("template <int N>\nvoid g(int *p) {\n    for (int c = 0; c < N; c++) {}\n}\n"
                      "template <int H>\nvoid f(int *p) {\n    g<2 * H + 1>(p);\n    g<7>(p + 1);\n}\n"
                      "template <int H>\nvoid e(int *p) {\n    g<H>(p);\n    g<4>(p);\n}\n")
    assert template_arguments(source, 3, "_Z1fILi3EEvPi") == {"N": "7"}
    assert template_arguments(source, 3, "_Z1eILi3EEvPi") == {}  # (calls that disagree)


def test_statements_offline(tmp_path: Path) -> None:
    """Early exits and iteration count pragmas of loop statements; an outer loop reported at the location of a loop in
    it gets the statement around that one which its own bundles are in."""
    text = (
        "for (int i = 0; i < 5; i++) {\n    if (x) break;\n    for (int j = 0; j < 3; j++) { if (y) break; }\n}\n"
        "AIE_LOOP_MIN_ITERATION_COUNT(4)\nfor (int k = 0; k < 2; k++) { switch (k) { case 0: break; } }\n"
        "AIE_LOOP_NO_UNROLL\nfor (int k = 0; k < 2; k++) g(k);\n"
    )
    statements = {statement.line: statement for statement in loop_statements(tokenize(text))}
    assert {line: statement.exits for line, statement in statements.items()} == {1: True, 3: True, 6: False, 8: False}
    assert [line for line, statement in statements.items() if statement.min_count] == [6]
    source = tmp_path / "k.cc"
    source.write_text("void f() {\n    for (int s = 0; s < 2; s++)\n    for (int sg = 0; sg < 4; sg++) {\n"
                      "        for (int j = 0; j < 8; j++)\n            g(j);\n        h(sg);\n    }\n}\n")
    sources = Sources(source)
    inner = SourceLoop(function="f", path="k.cc", line=4, column=9)
    read_statements([inner], sources=sources)
    assert (inner.line, inner.end_line, inner.trip) == (4, 5, 8)
    found = enclosing_statement([(("k.cc", 6),), (("k.cc", 6),)], [(inner, [(("k.cc", 5),)])], sources=sources)
    assert found is not None and (found[1].line, found[1].end_line) == (3, 7)
    assert enclosing_statement([(("k.cc", 1),)], [(inner, [(("k.cc", 5),)])], sources=sources) is None


NESTED = """f:                                      // @f
// %bb.0:                               // %entry
\tnop
.LBB0_1:                                // %outer
                                        // =>This Loop Header: Depth=1
                                        //     Child Loop BB0_2 Depth 2
                                        //     Child Loop BB0_3 Depth 2
\tnop
.LBB0_2:                                // %first
                                        //   Parent Loop BB0_1 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
\tjnz\tr0, #.LBB0_2
.LBB0_3:                                // %second
                                        //   Parent Loop BB0_1 Depth=1
                                        // =>  This Inner Loop Header: Depth=2
\tjnz\tr0, #.LBB0_3
// %bb.4:                               // %latch
                                        //   in Loop: Header=BB0_1 Depth=1
\tjnz\tr0, #.LBB0_1
.LBB0_5:                                // %last
                                        // =>This Inner Loop Header: Depth=1
\tjnz\tr0, #.LBB0_5
// %bb.6:                               // %exit
\tret\tlr
.Lfunc_end0:
"""


def test_pipeliner_order_offline() -> None:
    """The pre-RA pipeliner's remarks come in the order of LLVM's loop tree (top-level loops from the last, inner loops
    from the first, before their outer one): the k-th remark is the k-th loop's, whatever its line. With a remark
    missing, the alignment that keeps both orders and agrees with the blocks decides."""
    (function,) = parse_assembly(NESTED).values()
    loops = asm_loops(function)
    assert pipeliner_order(function, loops) == [5, 2, 3, 1]

    def remark(line: int, num_blocks: int | None = None, block: str = "") -> SourceLoop:
        return SourceLoop(function="f", path="k.cc", line=line, num_blocks=num_blocks, search_block=block)

    remarks = [remark(9), remark(3), remark(3), remark(3, num_blocks=4)]
    assert _match_source_loops(function, loops, remarks) == dict(zip([5, 2, 3, 1], remarks))
    remarks = [remark(9, block="last"), remark(6, block="second"), remark(2, num_blocks=4)]
    assert _match_source_loops(function, loops, remarks) == {5: remarks[0], 3: remarks[1], 1: remarks[2]}


def test_diagnosis_offline() -> None:
    """Why a loop stayed unpipelined: lock instructions, no zero-overhead loop, more ops in a slot than the largest II
    tried, else the IIs the post-RA pipeliner tried, from the busiest slot's count (not a port's) up; with the pre-RA
    pipeliner's reasons."""

    def loop(body: list[list[str]], *, zol: bool = True, reasons: tuple[str, ...] = (), iters: int | None = 8) -> LoopReport:
        return LoopReport(asm_body=body, zol=zol, prereject_reasons=list(reasons), hw_iters=iters, ii=len(body))

    stores = [["vst\t bmll0, [p1, #0]"]] * 3
    assert unpipelined_reason(loop([["acq\t#53, r1"], *stores])) == "lock instructions"
    assert unpipelined_reason(loop(stores, zol=False)) == "post-RA: not a zero-overhead loop"
    assert unpipelined_reason(loop(stores * 21)) == "post-RA: slot count 63 > 60, the largest II tried"
    assert unpipelined_reason(loop(stores * 15)) == "post-RA: no schedule at II 45..60"
    disabled = loop(stores, reasons=("Disabled by Pragma.",))
    assert unpipelined_reason(disabled) == "pre-RA: disabled by pragma; post-RA: no schedule at II 3..22"
    unknown = loop(stores, reasons=("The loop structure is not supported",), iters=None)
    text = "no minimum trip count known (AIE_LOOP_MIN_ITERATION_COUNT)"
    assert unpipelined_reason(unknown) == f"{text}; post-RA: no schedule at II 3..22"
    # a port above every slot raises the bound, not the first II tried
    ports = loop([["vldb\t x1, [p0], #64", "vlda\t x0, [p1], #64"]] * 4 + [["vshuffle\tx8, x9, x2, r0"]])
    assert ports.slots.search_start <= ports.slots.bound
    # a pipelined loop: the pre-RA plan and the stages that could not overlap
    planned = LoopReport(asm_body=stores * 2, sched="pre-RA", ii=6, ns=2, search_ii=4, zol=True, hw_iters=7)
    assert schedule_notes(planned) == ["the pre-RA plan had II=4; code generation and register allocation added 2"]
    single = LoopReport(asm_body=[*stores, ["nop"]], sched="post-RA", ii=4, ns=1, zol=True)
    assert schedule_notes(single) == [f"no overlap (NS=1): {text}"] and single.slack == 1


def test_spill_counts_offline(tmp_path: Path) -> None:
    """Spill code in the assembly counts instructions (the comments of a bundle run together)."""
    asm = (
        "f:                                      // @f\n"
        ".LBB0_1:                                // %for.body\n"
        "                                        // =>This Inner Loop Header: Depth=1\n"
        "\tvlda\t bmll2, [sp, #-512];\t\tvst\t bmhl0, [sp, #-384] // 64-byte Folded Reload64-byte Folded Spill\n"
        "\tst\t r8, [sp, #-64]                  // 4-byte Folded Spill\n"
        "\tjnz\t r0, #.LBB0_1\n"
        ".Lfunc_end0:\n"
    )
    (block,) = parse_assembly(asm)["f"].blocks
    assert (block.spills, block.spill_bytes, block.reloads, block.reload_bytes) == (2, 68, 1, 64)
    assert block.header and block.jumps == [".LBB0_1"]


def test_remarks_offline(tmp_path: Path) -> None:
    """The pre-RA pipeliner's remarks of a loop end with a terminal one: those after it at the same location are another
    loop's. A load without a memory bank counts for its function."""

    def remark(tag: str, pass_name: str, name: str, args: str) -> str:
        return (
            f"--- !{tag}\nPass: {pass_name}\nName: {name}\nDebugLoc: {{ File: k.cc, Line: 3, Column: 5 }}\n"
            f"Function: f\nArgs:\n{args}...\n"
        )

    records = tmp_path / "k.cc.yaml"
    records.write_text(
        remark("Analysis", "pipeliner", "canPipelineLoop", "  - String: 'Not a single basic block: '\n"
               "  - NumBlocks: '3'\n")
        + remark("Missed", "pipeliner", "canPipelineLoop", "  - String: Failed to pipeline loop\n")
        + remark("Analysis", "pipeliner", "schedule", "  - String: 'Minimal Initiation Interval too large: '\n"
                 "  - MII: '44'\n  - SwpMaxMii: '27'\n")
        + remark("Missed", "aie-multi-slot-pseudo", "missing-memory-bank", "  - Instruction: VLDA\n")
    )
    report = KernelReport(source=records)
    read_remarks(report, records)
    several, large = report.source_loops["f"]
    assert several.num_blocks == 3 and several.reasons == ["Not a single basic block: 3"]
    assert large.num_blocks is None and large.reasons == ["MII 44 above its limit 27"]
    assert report.bankless_loads == {"f": 1}


def test_inlining_chain_offline() -> None:
    """A .loc's comment lists the call sites it is inlined at, innermost first; a comment of another location (or
    none) leaves the .loc's own."""
    comment = (" .venv/x/aie_api/vector.hpp:1098:29 @[ src/artlite/include/kernel_lib.h:41:27 @[ "
               "/tmp/k/kernel.cc:0:3 @[ /tmp/k/kernel.cc:315:9 ] ] ]")
    assert inlining_chain("vector.hpp", 1098, comment) == (("vector.hpp", 1098), ("kernel_lib.h", 41),
                                                             ("kernel.cc", 315))
    assert inlining_chain("kernel.cc", 12, comment) == (("kernel.cc", 12),)
    assert inlining_chain("kernel.cc", 12, "") == (("kernel.cc", 12),)


def _zol_counts(asm: str) -> dict[int, int | None]:
    (function,) = parse_assembly(asm).values()
    return zol_iterations(function, asm_loops(function))


def test_zol_count_dataflow_offline() -> None:
    """Register values flow along the jumps: an if-chain's branch sees the lc register set before its jump, not
    the writes of the branch laid out between; a call clobbers the return-value registers, not the others."""
    asm = (
        "f:                                      // @f\n"
        "// %bb.0:                               // %entry\n"
        "\tmova\tr1, #2\n\teq\t r2, r0, r1\n\tjnz\t r2, #.LBB0_2\n\tnop\n"
        "// %bb.1:                               // %if.else\n"
        "\tmova\tr1, #1\n\teq\t r1, r0, r1\n\tj\t#.LBB0_4\n\tnop\n"
        ".LBB0_2:                                // %if.then\n"
        "\tadd.nc\tlc, r1, #-1;\t\tmovxm\tls, #.LBB0_3\n\tmovxm\tle, #.L_LEnd0\n"
        ".LBB0_3:                                // %for.body\n"
        "                                        // =>This Inner Loop Header: Depth=1\n"
        "\tnop\n.L_LEnd0:\n\tvst\t x2, [p1], #64\n"
        ".LBB0_4:                                // %if.end\n"
        "\tret\tlr\n"
        ".Lfunc_end0:\n"
    )
    assert _zol_counts(asm) == {3: 1}
    call = "\tjl\t#g\n" + "\tnop\n" * 5
    for register, count in (("r0", None), ("r16", 7)):
        asm = (
            "f:                                      // @f\n"
            "// %bb.0:                               // %entry\n"
            f"\tmova\t{register}, #8\n{call}\tadd.nc\tlc, {register}, #-1;\t\tmovxm\tls, #.LBB0_1\n"
            ".LBB0_1:                                // %for.body\n"
            "                                        // =>This Inner Loop Header: Depth=1\n"
            "\tnop\n"
            ".Lfunc_end0:\n"
        )
        assert _zol_counts(asm) == {1: count}, register


def test_address_map_offline() -> None:
    """The address map after a function gives its blocks' successors and their probabilities (ULEB128 numbers as
    .byte / .ascii, octal escapes included); without it the successors come from the jumps."""
    asm = (
        "\t.section\t.text.f,\"ax\",@progbits\n"
        "f:                                      // @f\n"
        ".Lfunc_begin0:\n"
        "// %bb.0:                               // %entry\n"
        "\tjnz\tr0, #.LBB0_2\n"
        ".LBB0_1:                                // %if.then\n"
        "\tnop\n"
        ".LBB0_2:                                // %if.end\n"
        "\tret\tlr\n"
        ".Lfunc_end0:\n"
        "\t.section\t.llvm_bb_addr_map,\"o\",@llvm_bb_addr_map,.text.f\n"
        "\t.byte\t4                               // version\n"
        "\t.byte\t3                               // number of basic blocks\n"
        "\t.byte\t0                               // BB id\n"
        "\t.uleb128 .Lfunc_begin0-.Lfunc_begin0\n"
        "\t.byte\t2                               // BB id\n"
        "\t.byte\t1                               // BB id\n"
        "\t.byte\t2                               // basic block successor count\n"
        "\t.byte\t1                               // successor BB ID\n"
        '\t.ascii\t"\\377\\377\\377\\377\\007"          // successor branch probability\n'
        "\t.byte\t2                               // successor BB ID\n"
        "\t.byte\t1                               // successor branch probability\n"
        "\t.byte\t1                               // basic block successor count\n"
        "\t.byte\t1                               // successor BB ID\n"
        '\t.ascii\t"\\200\\200\\200\\200\\b"          // successor branch probability\n'
        "\t.byte\t0                               // basic block successor count\n"
        "\t.section\t.text.f,\"ax\",@progbits\n"
    )
    (function,) = parse_assembly(asm).values()
    assert function.map_ids == [0, 2, 1]
    loops = asm_loops(function)
    assert successors(function, loops) == [[(2, (2**31 - 1) / 2**31), (1, 2**-31)], [(2, 1.0)], []]
    function.map_ids = []
    assert successors(function, loops) == [[(1, None), (2, None)], [(2, None)], []]


def test_tail_calls_offline() -> None:
    """A tail call (an unconditional `j` to a function symbol) is a call, one through a register an indirect one; a jump
    to a local label is not."""
    asm = (
        "f:                                      // @f\n"
        "// %bb.0:                               // %entry\n"
        "\tnopa\t;\t\tjl\t#g\n"
        "\tnopa\t;\t\tj\t#_ZN12_GLOBAL__N_11hEv;\t\tnopv\t\n"
        "\tjl\tp4\n"
        "\tj\t#.LBB0_2\n"
        ".Lfunc_end0:\n"
    )
    (block,) = parse_assembly(asm)["f"].blocks
    assert block.calls == ["g", "_ZN12_GLOBAL__N_11hEv", "*p4"]

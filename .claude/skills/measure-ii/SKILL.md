---
name: measure-ii
description: "artlite.measure_ii (a kernel's per-loop schedule: II, stages, trips, cycles, spills, bound) and artlite.variant_search (ranks variants of an operator's functions). Use when reading an ARTLITE_MEASURE_II report, measuring a loop's II, comparing variants, or when it disagrees with the assembly."
---

# Using `artlite.measure_ii` with an arbitrary C++ file

`artlite.measure_ii` compiles a kernel with Peano for AIE2P and reads the LLVM optimization record and the emitted
assembly. Its report answers, per loop:

- What is the **final initiation interval (II)**, and how far is it above the loop's **resource bound**?
- Which pipeliner produced the schedule (**post-RA** / **pre-RA**), or **why is the loop not pipelined**?
- How many times does it run (a hardware loop's `lc` is recovered from the assembly), and what does an entry cost:
  `prologue + iterations*II + epilogue`, inner loops and calls included?
- Does it spill, and which loops lose the most cycles?

Every shipped kernel's measurements are kept per app in `tests/schedule_ledger.jsonl`. In `tests/schedule_ledger.py`,
`record` compares the tree against it and `rank APP` weights a prefill chunk's loops; `test_app_designs.py` checks it.
A change to a kernel shows up there as the loops and functions whose schedule moved.
`python -m tests.schedule_ledger measure FILE.cc --fn RE` prints a rendered source's functions in the ledger's terms (a
row each: cycles, shortest path, bytes, stack, per loop II / spills / iterations), with a row per `--variant
'OLD=>NEW'` (a source rewrite) or `--include DIR` (other kernel headers): the quick A/B of a site in a whole design.
Several files compare renderings (a design before and after a change; `--first-include` gives the first one its tree's
headers).

## Running it

- **An operator**: `ARTLITE_MEASURE_II=1` prints the report of every kernel the process uses, cached designs too (they
  are not built again), and leaves the source and the assembly it read in the build's `asm/`, the path printed.
- **A `.cc` file** (a rendered `kernel.cc`, or one that starts with `#include "operators.h"`):

  ```bash
  source .venv/bin/activate  # in the repo root
  python -c "from artlite.measure_ii import measure; measure('/path/to/kernel.cc')"
  ```

  `clang_cmd=[...]` replaces the default command (`toolchain.clang_cmd_common()` + the target): it must have the
  operator's flags (e.g. `-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16`), otherwise the numbers describe other code than
  what runs. The same source and command are measured once per process; repeats print a one-line notice.
- In a probe, call an `inline`, `static` or template helper from a plain function: the report has only the functions
  that the object has. Give that function its buffers as pointer arguments, as a design does: a `static` array's known
  address reaches a `noinline` pass, which then sees one object behind two `__restrict` arguments and may not pipeline
  (kmath's sigmoid table pass: 46 cycles an iteration against II 11).
- Beside the source it writes `<src>.s` (the assembly to read), `<src>.annotated.s` (the same code with its source
  lines and branch probabilities) and `<src>.yaml` (the compiler's remarks).

## Reading the printed report

```
kernel.cc  (+ .s, .annotated.s, .yaml)
73 functions, 52112 B; 136 loops: 40 post-RA, 10 pre-RA, 9 unpipelined, 77 of several blocks

dit_out_vt, stack 64 B, code 720 B, call ? (runtime trip count)
  for.body @kernel.cc:1259: 4 blocks + 1 inner loop, 81 bundles, runtime trip
    cost <= n*(81 + 147) [without its calls; longest path; shortest 221 cy an iteration]
    calls: dit_zero2 (runtime trip count)
    for.body4 @kernel.cc:1264: pre-RA II=21 NS=2, bound 19 (mv, rm), trip 8 (7 + 1 peeled)
      cost 31 + 7*21 + 36 = 214 cy; 160 B; slots lda 2, ldb 8, st 9, mv 19, alu 6; mv: vshuffle 8, vconv.fp32.bf16 8, mov 2, vmov 1; rm: ...
      the pre-RA plan had II=16; code generation and register allocation added 5
```

- **A function**: its stack, code size and the cycles of one call (`?` with the reason when unknown). Functions without
  loops are listed in one paragraph, `No loops: name cycles / bytes, ...`.
- **A loop's place**: the IR name of its header block and its loop *statement*. `@mem.h:51 via kernel.cc:315`
  is a loop of an inlined helper and the line that calls it. A shortened block name (an inlined function's exit block)
  is followed by its asm label, `pop.exit186.7 (.LBB17_2)`, to find it in `<src>.s`. Inner loops are indented under
  their outer loop; the order is the code's.
- **`II=21 NS=2`**: an iteration starts every 21 cycles, two overlap. **`bound 19 (mv, rm)`**: the busiest issue slot
  or shared port of the body (the II cannot go below it), here two that tie. II near the bound: only fewer ops on that
  slot or port help; its ops are listed after the slot counts. II far above it: a recurrence, register pressure or the
  scheduler (`variant_search --why`).
- **`trip 8 (7 + 1 peeled)`**: the source loop has 8 iterations; the hardware loop runs 7, `NS-1 = 1` is in the
  prologue / epilogue. `runtime trip`: not a constant; `n` in the cost. `trip <= 6`: a `break`, `return` or `goto` may
  leave earlier.
- **`cost 31 + 7*21 + 36`**: prologue, iterations, epilogue. Both are whole blocks (the preheader and the exit).
  Between consecutive loops one block is both: it counts in the first loop's cost, and the second one prints it in
  parentheses, `cost (15) + 15*12 + 6 = 186 cy [(15): the epilogue of for.body @kernel.cc:122]`.
- **`4 blocks + 1 inner loop, 81 bundles`**: a loop of several blocks (never pipelined) with the bundles of its own
  blocks, which hold its inner loops' prologues and epilogues. An innermost one says `not pipelined: 4 blocks`: a
  branch or a call splits its body.
- **`⚠ spill code: 12 stores (768 B), 16 loads (1024 B)`**: the instructions of one iteration; a register wider than
  64 bytes moves in 64-byte parts (a 2048-bit accumulator: 4 stores). Outer loops that only reload pointers are not
  marked.
- **`the pre-RA plan had II=16`**: register allocation put moves or spills into the pre-RA schedule; try
  `AIE_PREPARE_FOR_POSTPIPELINING`.

The report ends with the loops that lose the most: `(II - bound)` times the iterations in one call of the function (`~`:
an unknown trip count on the way was taken as `trip_count`, 32). It is a list of candidates, not of what can be won: a
recurrence can hold an II above the bound. Functions are not weighted by their calls (`schedule_ledger rank` does that
for a prefill). Then come the loads without a data-memory bank (`__aie_dm_resource_*`; the compiler gives them the load
slots in turn), and pragmas the compiler dropped.

### Why a loop is not pipelined

```
for.body11 @kernel.cc:996: not pipelined, 95 bundles, bound 24 (st), trip 4
  cost 16 + 4*95 + 39 = 435 cy; 400 B; slots lda 13, ldb 13, st 24, vec 12, mv 20, alu 6
  pre-RA: no schedule; post-RA: no schedule at II 24..43
```

| printed | meaning | what helps |
|---|---|---|
| `lock instructions`, or a `calls:` line | neither pipeliner takes the loop | move the lock or the call out |
| `pre-RA: disabled by pragma` | `AIE_PREPARE_FOR_POSTPIPELINING` | nothing: it is intended |
| `pre-RA: no schedule`, `MII 44 above its limit 27` | the pre-RA pipeliner gave up; the post-RA one still tries | the next rows |
| `no minimum trip count known` | a run-time trip count: both pipeliners assume 1 iteration, so no stages can overlap | `AIE_LOOP_MIN_ITERATION_COUNT(n)`, or a constant count |
| `post-RA: not a zero-overhead loop` | several exits, or a count the compiler cannot compute before the loop | a counted loop |
| `post-RA: slot count 78 > 60` | it starts at the busiest slot's count and tries no II above 60 | split the loop, or unroll less |
| `post-RA: no schedule at II 24..43` | it tried 20 IIs from the busiest slot's count: a recurrence, registers, or a port it does not count | `variant_search --why` names it |

A loop pipelined with `NS=1` above its bound gets the same `no minimum trip count known` note.

### Paths: branches in a loop or a function

One iteration of a loop of several blocks, and one call of a function, is a path through its blocks: from the loop's
header to a back edge (or an exit), from the function's entry to a return. An inner loop is one node (all its
iterations), and a block's calls count where the path meets them. The printed cost is the longest path that takes no
*unlikely* edge:

```
for.cond @kernel.cc:1900: not pipelined: 4 blocks, 47 bundles, trip 2
  cost <= 2*(47 + 680) = 1454 cy [longest path; shortest 38 cy]
  calls: dit_scale<16> x3 (213 cy each), dit_scale<1> (41 cy)
```

- `longest path` with `<=`: no branch is marked, so the headline is the longest path, an upper bound. A rare branch
  with a call on it (a rescale, a mask on the last block) dominates it; the hot path is usually the shortest.
- `likely path; a..b cy` (no `<=`): the marked branches leave one path (a..b: the shortest and the longest over every
  edge); `longest likely path` (`<=`): unmarked branches remain among the likely ones. Mark a rare branch
  `if (c) [[unlikely]] { ... }` (or `__builtin_expect(c, 0)`; a call of a `[[gnu::cold]]` function counts too) to take
  it out of the headline. The marking also moves the block out of line, which changes the hot path's bundles a little
  either way: compare the likely path with the unmarked build's shortest path.
- Unlikely: an edge whose probability is below 1/10 of its block's likeliest edge (`costs.UNLIKELY`): marked branches
  weigh 1:2000, a cold callee 1:16, a loop's exit 1:31. The compiler's guesses for unmarked branches stay within 3:5
  and are no signal (a comparison with zero guesses `x != 0` true: `if (m[i]) call();` is "likely").
- `without its calls`: a callee's cost is unknown; the `calls:` line gives the reason: `runtime trip count`, `indirect
  call`, `not in this kernel` (a runtime-library function such as `__divsi3`), or the function further down that has
  one (`runtime trip count in q35mm_k23al`). A loop whose inner loop has an unknown cost prints no cost.

## What the numbers are taken from

- **The loops** are those of the final code: the assembly's loop comments (`=>This Loop Header: Depth=N`, `in Loop:
  Header=`) give every loop with its nesting and blocks, including those with branches that no remark describes.
- **II and NS** come from the one remark written after both pipeliners and register allocation (`!Passed
  pipeliner/schedule` with a `Pipeliner:` field: `postpipeliner`, `prepipeliner`, or `loop-aware` = unpipelined). The
  other II in the remarks ("Schedule found with Initiation Interval") is the pre-RA pipeliner's plan, routinely 1-2
  cycles shorter than the loop that runs.
- **Source lines**: the pre-RA pipeliner reports every loop once, in the order of LLVM's loop tree, with a source
  location; the k-th reported loop is the k-th of that order in the final code. An outer loop that carries the location
  of the loop starting its body moves to the statement around it.
- **Trip counts**: a hardware loop runs exactly `lc` times (`add.nc lc, rX, #imm`, read with start-of-bundle
  semantics); `rX` is followed along the control flow, any write other than a constant makes it unknown, a call
  clobbers `r0-r7` and `p0-p5`. Without a hardware loop, the count comes from the `for (i = A; i < B; i += S)` header
  when it is constant, template parameters taken from the instance (`conv8<256>`).
- **An iteration count that contradicts the source-level work reveals kernel bugs**: 74 iterations of a 7-store loop
  for 512 stores means an out-of-bounds tail (use a per-iteration unroll factor that divides the element count
  exactly).
- **Slots and ports**: `artlite/aie2p_isa.py`, generated from llvm-aie's TableGen at the wheel's commit by `python -m
  artlite.gen_isa_tables` (after a toolchain upgrade): each instruction's slot and the ports it holds, by mnemonic and
  the register kinds of its operands (a `vst` of a vector register reads QEY_RS, one of an accumulator does not). The
  ports: aie-kernel-loops `reference/machine-model.md`.

## The `KernelReport`

`measure(source, *, clang_cmd=None, verbose=True, trip_count=32, cache=True)` returns it.

- `report.loops`: a `LoopReport` per loop of the final code.
  - `function` (symbol), `block`, `header` (asm label), `depth`, `parent`, `inner`, `num_blocks` (inner loops' included).
  - `sched` (`"post-RA"` / `"pre-RA"` / `"none"`), `ii` (an unpipelined one-block loop's: its bundles; None for several
    blocks), `ns`, `prologue_bundles`, `epilogue_bundles`, `body_bundles`, `body_bytes` (its own blocks').
  - `slots` (`SlotCounts`: `pressure`, `bound`, `binding`, `describe(name)`), `slack` (II above the bound).
  - `hw_iters` (`lc`), `source_trip`, `trip_count` (the source loop's), `early_exit`, `min_count` (a pragma gives the
    minimum), `zol`.
  - `kernel_line` (None in a header), `source_ref` (`file:line`), `call_site`.
  - `loop_spills`, `loop_reloads`, `spill_bytes`, `reload_bytes`, `callees`, `search_ii`, `prereject_reasons`.
- `loop_cycles(report, loop)` (one entry into the loop) and `call_cycles(report, name)` (one call; `name` is the symbol,
  the printed name, `scale<16>`, or the demangled signature) return `Cycles`: `value` (the headline, as printed),
  `bound` (`<=`), `min` and `max` (the shortest and the longest path); None when a trip count or a callee is unknown.
- `report.layout`: per function its blocks in layout order (bundles, bytes); `report.flow`: the same with calls and
  successors, the graph the costs walk; `report.stack_bytes`; `report.issues`: the warnings printed at the end.
- `measure_ii.diagnosis`: `unpipelined_reason(loop)`, `ranked_slack(report)`.

## Variant search (variants of an operator's functions)

To compare pragmas or rewrites of a loop, use `artlite.variant_search` rather than a throwaway script. It renders
the operator's kernel, patches the target functions per variant, measures all variants in parallel and ranks them in
one table per loop.

```bash
python -m artlite.variant_search 'tests.decode.mmv.MmvOperator(fmt="Q5_K", n_tiles=4)' \
    --fn _q5k --pragmas none [--sub NAME OLD NEW] [--why] [--npu --region codes=_q5k]
```
```
mmvh_q5k_mm loop 1/1: for.body @kernel.cc:261, depth 1 (in base); ranked by cycles per entry
  variant  pragma    sched  II  NS  iters  cycles  body  spill  stack  lda  ldb  st  vec   mv  alu  lng    port  res bound
  base             post-RA  30   2    7+1     266    30      -      0    9   16   2   19  30*    0    0  qwb 16      30 mv
  none       none   pre-RA  38   2    7+1     325    38    0/3    128    9   19   2   19  28*    0    0  qwb 18      28 mv
  base: mv 30: mov 28, vmov 2
        post-pipeliner (debug llvm-aie): ResMII 30; tried II 30..30 -> II 30 (Physical)
          Physical: RecMII 27
  none: mv 28: mov 26, vmov 2
        post-pipeliner (debug llvm-aie): not a post-pipeliner candidate: No tripcount def
```

- Variants: a variant name collects several flags; `base` (the kernel as rendered) always comes first, and `@file`
  reads the text from a file.
  - `--pragmas` with the shorthands `post`, `none`, `iiN` and `post+iiN` replaces the pipelining pragma of the
    innermost rolled loops in the targets and in the `always_inline` helpers they call (`_mac` under `_mm`). A helper's
    pragma applies to all its callers, and a loop that calls a helper containing loops is not innermost. `--loop K`
    selects other loops (K counts the targets' rolled loops in source order, then the helpers' loops).
  - `--sub V OLD NEW` replaces text (it must match exactly once).
  - `--define V FN @def.cc` replaces a whole function. Patches may name functions as `kernel.cc` does
    (`<stem>_<name>_<hash>`; the hash follows the code, so a patched function and its callers get new hashes) or as
    rendered (`__artlite_<stem>_<name>`).
  - `--param V key=value` sets an operator / Jinja argument.
  - `--variants FILE.py` reads `VARIANTS = [Variant(...)]`.
- Program memory: the summary's `code B` covers the whole object. To get one core's bytes, walk the call graph (`jl`,
  tail `j`) from its entry kernels in each variant's `kernel.cc.s`, using the report's per-function block bytes
  (scriptable from `search()`; aie-kernel-perf-optimization section 5).
- Columns: `iters` is the ZOL count plus peeled iterations; `cycles` is per entry, including prologue and epilogue
  (the printed cost's headline; `a..b`: the shortest .. the longest of several paths, "Paths" above; the same in the
  summary's cycles per call); then come the loop body's ops per slot (llvm-aie's slot for each mnemonic; a `lng` op occupies both alu and mv).
  `port` is the busiest register / memory port shared by ops from several slots (`rm` is L_RM_PORT: shuffles,
  selects, broadcasts and every bfp16 push / flush; for `wm`, `qwa`, `qwb`, `qrs`, `dwm`, `ada` and `lck`, see
  aie-kernel-loops `reference/machine-model.md`). `res bound` is the busiest slot or port; `*` marks the
  binding ones, whose ops are listed below the table. A loop whose II is far above its slot counts and that fails with
  "out of resources" at every II is often port-bound.
- A one-block loop left unpipelined (or every loop, with `--why`) is compiled again by the debug build of llvm-aie
  (`ARTLITE_DEBUG_CLANG`, default `../llvm-aie/build/bin/clang++`). It reports ResMII, the IIs tried, RecMII /
  ScarceRegMII per mode, what failed at each II, and the chain of the most frequent "latency not met". The search
  stops at II 60 (`-aie-postpipeliner-maxii`) or after 20 IIs (`-maxtry-ii`). The report warns when that build's
  llvm-aie commit differs from the wheel's (and lists the commits in between that touch the AIE backend or CodeGen),
  because its traces may then differ from the shipped schedule.
- `--npu`: the builds compile in parallel, then each variant runs alone in a separate process. It reports the time of
  one dispatch (median and p10 over `--reps`) and, for each `--region NAME=FN[*N]`, the counters of the operator's
  `win=NAME` build (cycles, windows, memory and lock stalls) next to the static cycles of N calls of FN.
- Python API: `search(factory, kwargs, functions=..., variants=...)`, `print_report`, `run_npu`.

## When a report looks wrong

- **Compilation fails**: `report.returncode`, `report.diagnostics` (compiler crashes: aie2p-coding section 9).
- **`@?`, or "the compiler's remark matches no loop"**: the loop's schedule is right, but it has no source line. Look up
  its asm label and the `.loc` lines in `<src>.annotated.s`; the matching is in `measure_ii/match.py`.
- **It disagrees with the assembly or the compiler's remarks**: do not just note it; fix `src/artlite/measure_ii/` so
  that the next report is right. Its package docstring describes the model and the modules (`remarks`, `asm`, `match`:
  what the loops are; `costs`, `slots`, `diagnosis`: what is said about them; `render`: how); the tests are in
  `tests/test_measure_ii.py`. The compiler's own trace checks a reason or a bound (`variant_search --why`: ResMII, the
  IIs tried). A change measures the schedule ledger's rows again: refresh it in the same commit.

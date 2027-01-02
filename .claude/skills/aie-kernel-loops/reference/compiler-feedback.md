# Reading compiler feedback

## Contents
- measure_ii: the fast path
- Remark flags for a clang build
- Warnings that always print
- Assembly checks
- Symptom -> cause -> fix

## measure_ii: the fast path

- **An operator**: run `ARTLITE_MEASURE_II=1 python -c "from artlite.operators import X; X(...).compile()"`, or the
  operator's pytest with the variable set (a cached design is reported too). The report gives, per function,
  stack and code size; per loop, the scheduler, II, NS, resource bound, trip count, cost with calls, and spills, or why
  it is not pipelined; and at the end the loops with the most cycles above their bounds. The `.s`, annotated `.s` and
  remarks YAML lie beside the `.cc` in the build's `asm/` (the path is printed).
- **A standalone `.cc`** starting with `#include "operators.h"`: call `artlite.measure_ii.measure(path)` (pass
  `clang_cmd` when the operator adds flags).
- The fields, the printed lines, and which II numbers are real are described in the **measure-ii** skill. In short:
  only the final `!Passed pipeliner/schedule` remark (after register allocation) describes the code that runs, and
  multi-block loops are never pipelined.
- **If measure_ii disagrees with the assembly, fix measure_ii** (`src/artlite/measure_ii/`, tests in
  `tests/test_measure_ii.py`). It is the shared source of truth.

## Remark flags (clang)

```
-Rpass=postpipeliner
-Rpass-missed='postpipeliner|aie-multi-slot-pseudo'
-Rpass-analysis='aie-hardware-loops|aie-asm-printer'
-fsave-optimization-record -foptimization-record-file=<path>
```

| pass | reports |
|---|---|
| `postpipeliner` Passed / Missed | II, NS, prologue / epilogue bundles, or why no schedule was found ("Longest circuit does not fit II") |
| `aie-hardware-loops` | `Zero-Overhead-Loop: true/false` per loop |
| `aie-asm-printer` | `BundleCount` per block (= cycles for straight-line code; = II for a pipelined body) and `ByteCount` |
| `aie-multi-slot-pseudo` | a load without a DM bank annotation |

Debug builds of llvm-aie (`-mllvm -debug-only=...`) show why the post-pipeliner rejects an II (`variant_search --why`
runs one).

## Warnings (no flags needed)

- `-Wpass-failed`: an `AIE_*` pragma was dropped.
- `No memory bank assigned to load in function ...`: add a `__aie_dm_resource_*` qualifier and keep it through casts.
- `checks.py` (runs on every compile, `docs/development.md` "Operators"): checks stack, kernel signatures, rounding,
  and runtime-library arithmetic.

## Assembly checks (`kernel.cc.s`, `ARTLITE_GENERATE_ASM=1`)

- **Loop body**: the lines between the loop label and `.L_LEnd*`, one bundle per line. Count the per-slot ops there
  (`machine-model.md`).
- **Spills**: `Folded Spill` / `Folded Reload` inside the body mean the reported II is not what you pay; a pre-RA
  `NS > 4` usually means spills too. Restructure (fewer live accumulators, `restructurings.md` R1) or switch
  to the other pipeliner.
- **Frame size**: `paddxm [sp], #N` in the prologue. A stack overflow silently corrupts the neighbouring buffer, often in
  an alternating-buffer (parity) pattern (`aie2p-coding` section 10).
- **Calls**: `jl` to `__divsi3`, `__mulsf3`, `__gtsf2`, ... in a hot function means that division or scalar float math
  survived (`llvm-nm X.o | grep __` lists them).
- **Switches**: a jump table or a chain of compares and branches in a loop body usually comes from a run-time piece of a
  4-register accumulator (`al::extract<16>(acc64, j)`; a `__modsi3` call too if `j` may be negative). Unroll the loop.
- **Size**: run `llvm-nm --print-size --size-sort` on `kernel.o` or the core ELF. Sudden growth means spills, an
  unexpected full unroll, or a soft-float library pulled in (program memory: aie-kernel-perf-optimization section 5).

## Symptom -> cause -> fix

| symptom | usual cause | fix |
|---|---|---|
| pre-RA pipelined, but body > II or spills | register allocation broke the pre-RA plan | `AIE_PREPARE_FOR_POSTPIPELINING` |
| post-RA II far above ResMII, "out of resources" at every II | a shared port is saturated (shuffles + panel pushes on `L_RM_PORT`; `variant_search`'s `port` column) | use fewer shuffles: broadcast + transpose expansions, transposes before the arithmetic (`restructurings.md` R7) |
| post-RA II far above ResMII, no spills | a loop-carried dependency, a pointer kept live across the whole iteration, or unprovable memory independence | load inside the iteration; use separate walking load / store pointers; use distinct `__restrict` parameters (`pipelining.md`) |
| alu-bound loop (`lshl`, `and`, `or`) | indices decoded from a flat loop counter | use `add_2d_ptr` / `add_3d_ptr` walks (`restructurings.md` R8) |
| a copy or other 1-D loop far above its slot counts, a `lshl` + `add` per pointer | the pointers share one index | walk each pointer (`restructurings.md` R8) |
| an unpipelined outer loop around a short pipelined inner loop | the inner prologue and epilogue run on every outer iteration | flatten the nest into one walked loop (`restructurings.md` R8) |
| "Minimal Initiation Interval too large" / RecMII = the whole chain | loads and stores through pointers into one buffer (no noalias scopes) | move the loop into a separate function with distinct `__restrict` parameters (`pipelining.md` "A store that may alias") |
| gathers (`vldb.4x64`) in a loop that does not pipeline: RecMII runs through the next iteration's loads | the gathers carry no memory operand, so each one is ordered against every load and store; llvm-aie gives them one only when each base in the address vector is a separate global or pointer parameter (not one pointer plus an offset, not one pointer used twice) | use static tables, or pass each table copy as a parameter (`km.table_pass(table_arg=True)`: II 49 -> 22) |
| not pipelined, "Not a single basic block" | a branch, a switch (a run-time piece of a 4-register accumulator), or a call in the body | use a select instead of an if; unroll lane loops; hoist the branch; split the loop (fission) |
| not pipelined, or `NS=1` above the bound: "no minimum trip count known" (the pre-RA remark: "The loop structure is not supported") | a runtime trip count: both pipeliners assume a single iteration | `AIE_LOOP_MIN_ITERATION_COUNT(n)`, or a constant trip count (Jinja) and a masked tail |
| not pipelined, a lock instruction or a call in the body | neither pipeliner takes such a loop | move it out of the loop, or inline the callee |
| a long elementwise chain with II = its latency | fp32-emulated steps in one dependence chain | use a LUT or algebraic identity rewrite, or split the loop (`restructurings.md` R3) |
| II jumps after adding a stream | a third bank shares a load slot with the heaviest stream, or a third panel stream was added | reorder the first loads or change bank annotations (`machine-model.md`); keep two panel streams per loop (`pipelining.md`) |
| "not a zero-overhead loop" | several exits, or a count that is not known before the loop | use a counted loop |
| large prologue + epilogue vs. `iters * II` | high NS on a short trip count | use fewer stages or a longer trip (merge loops), or accept it |
| good schedule, but 20-30% more cycles per window on the NPU than static cycles | bank conflicts, read-modify-write of L1 accumulators, spills next to streams | keep accumulators in registers; `pin_l1_buffers` (aie-kernel-perf-optimization `bank-conflicts.md`) |
| a compiler crash, or wrong results only in some variants | a Peano trap | `aie2p-coding` section 9 |
| `section '.text' will not fit in region 'program'` | inlined copies of big helpers, unrolls, control code | aie-kernel-perf-optimization section 5 |
| stack check fails after a change | an inlined fp32 chain, or unrolling pipelined code | mark the helper `noinline`; re-measure `stack N B` |

# Loop pragmas and per-loop hints (Peano)

All macros live in `src/artlite/include/operators.h`, which is auto-included into every RTC kernel. Place them
immediately before the `for` statement; they apply to that loop only. Never write raw `#pragma clang loop`.

## Contents
- Pragma macros
- Per-loop backend hints (`AIE_LOOP_HINT`)
- Global backend options (clang_flags)

## Pragma macros

| macro | effect |
|---|---|
| `AIE_LOOP_RANGE(min,)` / `AIE_LOOP_RANGE(min, max)` | Trip-count bounds; they gate pipelining, ZOL, and guard removal. Not needed when the bound is a Jinja-rendered constant: the hardware-loop pass attaches a constant trip count as the same metadata, giving the same asm. |
| `AIE_LOOP_MIN_ITERATION_COUNT(N)` / `AIE_LOOP_MAX_ITERATION_COUNT(N)` | The two halves of `AIE_LOOP_RANGE`. The minimum also caps the post-RA pipeliner's stage count ("trip count too small for the stages" in `variant_search --why`), so specify the actual minimum trip count rather than a conservative lower bound (raising the vision overlay's epilogue loops from 4 to 16 took II 4 -> 2, 3 -> 2, and 2 -> 1). A runtime trip count without a minimum keeps a loop to one stage: the 8-slot `xacc` loop (without its weights) took II 26 in one stage -> 15 in two with a minimum of 2. Entering the loop with fewer iterations than the specified minimum produces wrong results. |
| `AIE_PREPARE_FOR_POSTPIPELINING` | `pipeline(disable)`: skips the pre-RA pipeliner so that the post-RA pipeliner schedules the loop. |
| `AIE_TRY_INITIATION_INTERVAL(N)` | Pre-RA pipeliner: searches II from the MII up to N (Peano turns on `-pipeliner-pragma-as-max-ii`), with no stage-count cap and no hand-off to the post-RA pipeliner. Post-RA: sets the exact solver's target II. This is the per-loop form of `-aie-pipeliner-max-stagecount` (below). Combining it with `AIE_PREPARE_FOR_POSTPIPELINING` is a compile error. Try it on every post-RA loop above its bound: on gather loops the post-pipeliner's heuristic search stops early (IQ3_S's decode panels went from II 40 to 29, the IQ4 prefill dequant from 28 to 21), and any target from the bound to a few above it gives the same result. |
| `AIE_LOOP_UNROLL(N)` / `AIE_LOOP_UNROLL_FULL` / `AIE_LOOP_NO_UNROLL` | Unrolling control. `UNROLL_FULL` on a short loop whose index selects vector lanes (`extract<8>(j)`, `insert(j, ...)`) turns a switch into constant lanes, matching the schedule of manually unrolled code (IQ3_XXS's gather and MMUL loops). `NO_UNROLL` on outer loops keeps program memory and stack in check. Peano leaves short constant loops rolled even at -O2 and in `minsize` code, emitting a ~180 B ZOL with its setup instead of straight-line loads and stores (~8 B per load, and fewer cycles); `al::copy` (8 loads), `al::zero` (16 stores) and `al::stage_row` (16 rows) unroll themselves up to a size. A template's short loop takes the pragma under a condition on its trip count (`{% if HD <= 128 %}`, `N <= 256 ? N / 32 : 1`), set by measuring each instance's bytes, cycles and stack with the pragma (`schedule_ledger measure --variant`): about a third of such loops shrink, and a body with calls, several live vectors or a two-sided clamp grows unrolled or takes a stack frame. Unrolling an inner loop leaves its outer loop innermost, where it can pipeline (`prefill_norm`'s `ra2` token loop). |
| `AIE_LOOP_VERSIONING` | An IR pass clones an innermost loop into a pipelined high-trip copy and a plain low-trip copy behind a runtime guard (for runtime trip counts only). |

## Per-loop backend hints

`AIE_LOOP_HINT(key, value)` attaches `llvm.loop.hint.<key>` metadata, which selected backend passes read as a per-loop
override of their `cl::opt`. Only the keys below have consumers; any other key is silently dead metadata. Enum options
take integers (use the macros).

| macro | key | effect |
|---|---|---|
| `AIE_LOOP_GPR_REALLOC` | `aie-gpr-realloc` | the WAW rewriter also re-allocates scalar / pointer registers |
| `AIE_LOOP_REALLOC_LOOPAWARE` | `aie-realloc-loopaware` | the rewriter's LRU wraps around the loop back-edge |
| `AIE_LOOP_AGGRESSIVE_REALLOC` | `aie-aggressive-realloc` | also de-allocates live-through registers |
| `AIE_LOOP_WAW_MIN_LAT(N)` | `aie-waw-reg-rewrite-min-lat` | minimum latency considered for WAW rewriting (default 3) |
| `AIE_LOOP_REALLOC_II_BIAS(N)` | `aie-realloc-ii-bias` | MinII bias in swpaware mode |
| `AIE_LOOP_REG_REWRITE_{BASIC,LATENCYAWARE,SWPAWARE,SWPAWARE_AUTO}` | `aie-reg-rewrite-mode` | rewriting mode (0/2/3/4; default auto = 1) |
| `AIE_LOOP_NO_PRESCHEDULER` | `aie-disable-prescheduler` | the pre-RA scheduler skips this single-block loop; the pipeliners still run (`AIE_PREPARE_FOR_POSTPIPELINING` skips it too, but also the pre-RA pipeliner) |
| `AIE_LOOP_IGNORE_MEM_DEPS` | `aie-safe-to-ignore-memory-deps` | The scheduler ignores the dependences between this loop's loads and stores (two stores keep their order), including the compiler's own spill / reload pairs. Use it only for spill-free loops whose dependences you know are false (a spilling k=32 MAC loop miscompiled); prefer distinct `__restrict` helper parameters. |
| `AIE_LOOP_OLP_WAR_RENAME` | `aie-olp-war-rename` | WAR renaming in the epilogues of outer-loop-pipelined loops |
| `AIE_LOOP_OUTER_PIPELINING` / `_NO_OUTER_PIPELINING` | `aie-enable-outer-loop-pipelining` | the IR outer-loop pipeliner (put it on the OUTER loop) |
| `AIE_LOOP_OUTER_MIN_TRIP_COUNT(N)`, `_NO_SPLIT_PROLOGUE`, `_LEAN_STAGE0`, `_SPECULATIVE` | `aie-outer-loop-pipelining-*` | outer-loop pipeliner tuning |

The outer-loop pipeliner (llvm-aie's PERF_OPT_GUIDE "Outer Loop Pipelining": its requirements, the stage-0 choices,
how to check that it ran) takes a counted outer loop around one zero-overhead inner loop and nothing else (no `if`);
compute index math with selects, not division. It prefetches stage 0 (the next iteration's loads) under the inner loop
and peels the last iteration unless `_SPECULATIVE` lets it read one iteration past the end. With `_SPECULATIVE`, the
prefill attention's scores over (pair of row blocks, K unit), four 8-iteration MMUL loops dominated by their ramps and
stores, took 494 cycles per chunk instead of 2 x 266; without it, it was slower than no hint (647 static cycles vs.
584). `_LEAN_STAGE0` (prefetch only the loads and their addresses, fewer registers held across the inner loop) is
the variant to try next: SD 1.5's d-80 scores 303 against 342 cycles (352 B smaller), the prefill norm's pass A over 8
tokens -10%, InkMix's pass B -8 to -13%. `-mllvm -aie-enable-outer-loop-pipelining` on every eligible loop of a file
finds candidates (mostly slower; it asserts in the sibling-loop merger on some kernels: "OLP latch predecessor must be
a single-block inner loop").

`AIE_LOOP_NO_PRESCHEDULER` is the hint to try when a toolchain update leaves a loop unpipelined or above its old II:
the pre-RA scheduler's order can leave the post-RA pipeliner no schedule (ResidualNorm's update loop: 58 cycles an
iteration, II 37 without it). Applied to every loop of every kernel it made 81 functions faster and 343 slower: choose
per loop (the fp32-C MAC loops of `gemm/mac.cc.jinja`: II 38-48 with up to 16 spills -> II 36-37 without).

These hints are cheap to sweep. On the 4-accumulator MMUL loop none of them improved II alone (the fix was structural:
`machine-model.md` "Worked example"); on loops bound by false dependences or renameable WAW chains, they can.

`AIE_LOOP_REG_REWRITE_BASIC` is the most useful hint, but only when applied selectively per loop. Applied to every loop
of every Artlite kernel (1358 loops), it made 23 faster, 50 slower, and left the rest unchanged:

- wins: a post-RA pipelined loop that the default rewrite left above its slot bound (the Q3_K dequant's code-byte loop:
  II 34 -> 28, the mv bound) and a pre-RA pipelined transpose loop (the decode GEMV's `_dtab`: II 13 -> 11);
- losses when applied to a whole file: up to 39% slower per kernel (the GemmQ SiLU and SD 1.5 row epilogues).

`AIE_LOOP_REG_REWRITE_LATENCYAWARE` matched it on the Q3_K loop only. The default rewrite's choices shift between
llvm-aie builds: when a toolchain update moves a loop's II, try this hint first.

Debug switch: `-mllvm --aie-ignore-loop-hints` disables every hint.

## Global backend options

Some options are plain `cl::opt`s read globally rather than per loop, so they only take effect as operator-level
`clang_flags=[...]`:

- `-mllvm -aie-postpipeliner-maxii=N -mllvm -aie-postpipeliner-maxtry-ii=M` widen the post-RA II search range (defaults
  60 / 20; mlir-aie's `mm_bfp_mixed.cc` uses 120 / 50). They help only loops whose schedule exists above the default
  search window; they do not fix register-pressure or acyclic-resource failures. No pragma or loop hint widens the window
  (`AIE_TRY_INITIATION_INTERVAL(75)` on a loop with ResMII ~72 left it unpipelined). They apply to every loop of the
  file: other loops change schedule too, and the file compiles slower (the DiT core: 6.2 s by default, 10.8 s with
  maxii 120).
- `-mllvm -aie-postpipeliner-heuristic-runs=N` (default 11): the post-pipeliner's budget per converging heuristic.
  20 gives Q5_K's GemmQd dequant II 50 (51 at 11), 40 gives II 48 and the prefill attention's P V loop II 18 (20): no
  per-loop form exists, and the flag changes every loop of the file.
- `-mllvm -aie-pipeliner-max-stagecount=N` (default 3): the pre-RA pipeliner rejects schedules with more stages
  (`AIEBasePipelinerLoopInfo` `canAcceptII`). For a hardware loop without a pragma, a schedule over the cap with II < 11
  (`-aie-postpipeliner-cutoff`) is left to the post-RA pipeliner instead. The option never applies to loops with an II
  pragma, and the pre-RA pipeliner skips every loop whose MII > 27 (`-pipeliner-max-mii`). Per loop, use
  `AIE_TRY_INITIATION_INTERVAL(N)`: on gemm_q's header copies it gives exactly the flag's schedules (II 9 -> 6 and
  13 -> 7, with 5 and 4 stages) without touching other kernels.

Flags change the kernel's cache key and apply to every loop in the file; measure all loops after adding one.

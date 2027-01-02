# Loop pragmas and per-loop hints (Peano)

All macros live in `src/artlite/include/loops.h` (every kernel gets it through `operators.h`). Place them
immediately before the `for` statement; they apply to that loop only. Never write raw `#pragma clang loop`.

## Contents
- Pragma macros
- Per-loop backend hints (`AIE_LOOP_HINT`)
- Which hint to try
- Global backend options (clang_flags)

## Pragma macros

| macro | effect |
|---|---|
| `AIE_LOOP_RANGE(min,)` / `AIE_LOOP_RANGE(min, max)` | Trip-count bounds; they gate pipelining, ZOL, and guard removal. Not needed when the bound is a Jinja-rendered constant: the hardware-loop pass attaches a constant trip count as the same metadata, giving the same asm. |
| `AIE_LOOP_MIN_ITERATION_COUNT(N)` / `AIE_LOOP_MAX_ITERATION_COUNT(N)` | The two halves of `AIE_LOOP_RANGE`. The minimum also caps the post-RA pipeliner's stage count ("trip count too small for the stages" in `variant_search --why`), so specify the actual minimum trip count rather than a conservative lower bound (raising the vision overlay's epilogue loops from 4 to 16 took II 4 -> 2, 3 -> 2, and 2 -> 1). A runtime trip count without a minimum keeps a loop to one stage: the 8-slot `xacc` loop (without its weights) took II 26 in one stage -> 15 in two with a minimum of 2. Entering the loop with fewer iterations than the specified minimum produces wrong results. |
| `AIE_PREPARE_FOR_POSTPIPELINING` | `pipeline(disable)`: skips the pre-RA pipeliner so that the post-RA pipeliner schedules the loop. |
| `AIE_TRY_INITIATION_INTERVAL(N)` | Pre-RA pipeliner: searches II from the MII up to N, also for a loop whose MII is over 27, with no stage-count cap and no hand-off to the post-RA pipeliner. Post-RA: sets the exact solver's target II. The first thing to try on a loop far above its bound or unpipelined ("Which hint to try"). Once the pre-RA pipeliner takes the loop, every larger N gives the same schedule, so one generous constant (40, 90) serves all of a template's configurations; a smaller N can leave the loop to the post-RA pipeliner, which is sometimes faster (HcMix's `hm_o`: II 10 at N = 10, 12 from 11 up). Its schedules overlap more iterations, which takes stack for spills (64-500 B as a rule, up to 1.2 KB: check the core's `STACK`) and code bytes. Combining it with `AIE_PREPARE_FOR_POSTPIPELINING` is a compile error. |
| `AIE_LOOP_UNROLL(N)` / `AIE_LOOP_UNROLL_FULL` / `AIE_LOOP_NO_UNROLL` | Unrolling control. `UNROLL_FULL` on a short loop whose index selects vector lanes (`al::extract<8>(v, j)`, `v.insert(j, ...)`) turns run-time shifts, selects and stack accesses (a switch for an `al::acc<64>`'s pieces) into constant lanes, matching the schedule of manually unrolled code (IQ3_XXS's gather and MMUL loops). `NO_UNROLL` on outer loops keeps program memory and stack in check. Peano leaves short constant loops rolled even at -O2 and in `minsize` code, emitting a ~180 B ZOL with its setup instead of straight-line loads and stores (~8 B per load, and fewer cycles); `al::copy` (8 loads), `al::zero` (16 stores) and `al::stage_row` (16 rows) unroll themselves up to a size. A template's short loop takes the pragma under a condition on its trip count (`{% if HD <= 128 %}`, `N <= 256 ? N / 32 : 1`), set by measuring each instance's bytes, cycles and stack with the pragma (`schedule_ledger measure --variant`): about a third of such loops shrink, and a body with calls, several live vectors or a two-sided clamp grows unrolled or takes a stack frame. Unrolling an inner loop leaves its outer loop innermost, where it can pipeline (the norms' pass A over 8 tokens: `prefill/norm/pass_a.cc.jinja`). |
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
| `AIE_LOOP_SUBTREE_PRESSURE` | `aie-premisched-subtree-pressure` | the pre-RA scheduler finishes one operand chain before it starts the next (fewer registers live in a loop of independent accumulator chains); no effect with either way of skipping the pre-RA scheduler |
| `AIE_LOOP_IGNORE_MEM_DEPS` | `aie-safe-to-ignore-memory-deps` | The scheduler ignores the dependences between this loop's loads and stores (two stores keep their order), including the compiler's own spill / reload pairs. Use it only for spill-free loops whose dependences you know are false (a spilling k=32 MAC loop miscompiled); prefer distinct `__restrict` helper parameters. |
| `AIE_LOOP_OLP_WAR_RENAME` | `aie-olp-war-rename` | WAR renaming in the epilogues of outer-loop-pipelined loops |
| `AIE_LOOP_HINT(aie-enable-olp-war-solver, 1)` | `aie-enable-olp-war-solver` | the exact solver for those renames (on the outer loop; off by default: it can change results) |
| `AIE_LOOP_OUTER_PIPELINING` / `_NO_OUTER_PIPELINING` | `aie-enable-outer-loop-pipelining` | the IR outer-loop pipeliner (put it on the OUTER loop) |
| `AIE_LOOP_OUTER_MIN_TRIP_COUNT(N)`, `_NO_SPLIT_PROLOGUE`, `_LEAN_STAGE0`, `_SPECULATIVE` | `aie-outer-loop-pipelining-*` | outer-loop pipeliner tuning |

The outer-loop pipeliner (llvm-aie's PERF_OPT_GUIDE "Outer Loop Pipelining": its requirements, the stage-0 choices, how
to check that it ran) takes a counted outer loop around one zero-overhead inner loop and nothing else (no `if`);
compute index math with selects, not division. It prefetches stage 0 (the next iteration's loads) under the inner loop
and peels the last iteration unless `_SPECULATIVE` lets it read one iteration past the end. With `_SPECULATIVE`, the
prefill attention's scores over (pair of row blocks, K unit), four 8-iteration MMUL loops dominated by their ramps and
stores, took 494 cycles per chunk instead of 2 x 266; without it, it was slower than no hint (647 static cycles vs.
584). `_LEAN_STAGE0` (prefetch only the loads and their addresses, fewer registers held across the inner loop) is the
variant to try next (a weighted sum of 3 to 5 fp32 rows: -8 to -13%). Where it finds nothing to move, the code is that of
the loop without the hints (SD 1.5's d-80 scores: 303 cycles, 347 with the default stage 0).
`-mllvm -aie-enable-outer-loop-pipelining` on every eligible loop of a file finds candidates (mostly slower). The
compiler asserts ("OLP latch predecessor must be a single-block inner loop") when the pre-RA pipeliner has expanded the
inner loop: give that loop `AIE_PREPARE_FOR_POSTPIPELINING`.

## Which hint to try

Each hint, put on all the loops above their bounds of a kernel at once, in the 332 kernels of the shipped designs that
spend 10% or more of their cycles above those bounds, in place of the loops' pipelining pragma (their other pragmas
stay; faster / slower: by 3% or more):

| pragma | faster | slower | median gain |
|---|---|---|---|
| `AIE_TRY_INITIATION_INTERVAL`, one below the present II (loops 5 or more above their bound) | 95 | 61 | 16% |
| the same at the bound | 51 | 77 | 11% |
| `AIE_PREPARE_FOR_POSTPIPELINING` | 36 | 97 | 12% |
| `AIE_PREPARE_FOR_POSTPIPELINING AIE_LOOP_REG_REWRITE_BASIC` | 46 | 117 | 11% |
| `AIE_LOOP_REG_REWRITE_SWPAWARE` | 32 | 96 | 7% |
| `AIE_LOOP_SUBTREE_PRESSURE` | 26 | 86 | 8% |
| `AIE_LOOP_NO_PRESCHEDULER` | 26 | 132 | 12% |
| `AIE_LOOP_GPR_REALLOC` | 24 | 62 | 8% |
| `AIE_LOOP_REG_REWRITE_BASIC` | 23 | 61 | 9% |

Every hint loses more often than it wins, except a generous II target on a loop well above its bound, and a loop's own
pragma can be the wrong one: choose per loop, and measure every configuration that renders it, its bytes and stack too.
A hint that wins at one shape and loses at another goes under a Jinja condition; between two instances of one C++
template, make the loop's body an `always_inline` lambda and write a loop over it, with its own pragmas, in each
`if constexpr` branch (the same code as with the body in the loop: `decode/design.strip4.cc.jinja`'s `_hstrip`).

- **An II target** first, alone: it can take an unpipelined loop of 40 to 100 cycles an iteration to 40 to 70% of that
  (GdnOut's row norms: 85 -> 35; the DiT's Conv residual: 48 -> 34); about half of such loops stay as they are.
- **With `AIE_LOOP_SUBTREE_PRESSURE` or `AIE_LOOP_NO_PRESCHEDULER`** where the target leaves spills or a high II: the
  pre-RA scheduler's order decides what the pipeliner can overlap (the norms' panel loops: II 12 with the first, 14 and
  2 spills with the target alone; DFlash's conv-in: 1132 cycles with the second, 1456 with the target alone).
- **`AIE_PREPARE_FOR_POSTPIPELINING`** for short bodies whose registers fit: less stack and often fewer bytes (the decode's
  input strip without weights: 877 cycles, 512 B of code and 256 B of stack; with an II target 886, 672 B and 448 B).
- **The rewrite modes and `AIE_LOOP_GPR_REALLOC`** on a post-RA pipelined loop above its slot bound (a dequant's panels:
  II 18 -> 14 with BASIC; the split attention's gated output: 32 -> 24 with SWPAWARE), or alone on a pre-RA pipelined
  one. SWPAWARE takes `q40_mm`'s loop from II 16 to 12 at 4 slots and is slower at 8.

On the 4-accumulator MMUL loop none of them improved II alone (the fix was structural: `machine-model.md` "Worked
example"). The default rewrite's choices shift between llvm-aie builds: when a toolchain update moves a loop's II, run
`variant_search` with these first.

Debug switch: `-mllvm --aie-ignore-loop-hints` disables every hint.

## Global backend options

Some options are plain `cl::opt`s read globally rather than per loop, so they only take effect as operator-level
`clang_flags=[...]`:

- `-mllvm -aie-postpipeliner-maxii=N -mllvm -aie-postpipeliner-maxtry-ii=M` widen the post-RA II search range (defaults
  60 / 20; mlir-aie's `mm_bfp_mixed.cc` uses 120 / 50). They help only loops whose schedule exists above the default
  search window; they do not fix register-pressure or acyclic-resource failures. No pragma or loop hint widens this
  window, but an II target makes the pre-RA pipeliner search past it. They apply to every loop of the file: other loops
  change schedule too, and the file compiles slower (the DiT core: 6.2 s by default, 10.8 s with maxii 120).
- `-mllvm -aie-postpipeliner-heuristic-runs=N` (default 11): the post-pipeliner's budget per converging heuristic.
  40 gives the prefill attention's P V loop II 18 (20): no per-loop form exists, and the flag changes every loop of the
  file.
- `-mllvm -aie-pipeliner-max-stagecount=N` (default 3): the pre-RA pipeliner rejects schedules with more stages
  (`AIEBasePipelinerLoopInfo` `canAcceptII`). For a hardware loop without a pragma, a schedule over the cap with II < 11
  (`-aie-postpipeliner-cutoff`) is left to the post-RA pipeliner instead. The option never applies to loops with an II
  pragma, and without one the pre-RA pipeliner skips every loop whose MII > 27 (`-pipeliner-max-mii`). Per loop, use
  `AIE_TRY_INITIATION_INTERVAL(N)`: on gemm_q's header copies it gives exactly the flag's schedules (II 9 -> 6 and
  13 -> 7, with 5 and 4 stages) without touching other kernels.

Flags change the kernel's cache key and apply to every loop in the file; measure all loops after adding one.

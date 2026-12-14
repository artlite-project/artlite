---
name: aie-kernel-loops
description: Write AIE2P (NPU2) kernel loops that pipeline (Peano / llvm-aie). Load it before writing or changing any kernel loop in Artlite (a new operator, an epilogue, a dequantization, a prologue), not only when optimizing, and when a loop spills, is not pipelined, or runs above its bound. Covers the source rules every hot loop follows (compile-time shapes, one function per loop with distinct __restrict parameters, DM-bank qualifiers, vector widths, no division, branches, calls or scalar float, compile-time lanes, pointer walks, at most 4 live accumulators, tables as worker Buffers, kernel name prefixes, noinline boundaries), bounding a loop by slots, ports and registers, the measure_ii / variant_search iteration, the two pipeliners (the post-pipeliner's II window of 60, its register rules, shared ports, loop-invariant constants that spill, at most two panel streams, dependence chains), loop pragmas and per-loop hints, and reading compiler feedback.
---

# AIE2P kernel loops (Peano)

A loop that breaks one of the rules below usually loses more than any later tuning gains, and the same mistakes
recur in every new kernel. Read sections 2 and 3 in full before writing a loop.

Reference files (read the one each step points to):

| file | read when |
|---|---|
| [reference/machine-model.md](reference/machine-model.md) | computing a loop's bound: slots, shared ports, registers, latencies, load-slot binding, a worked example |
| [reference/compiler-feedback.md](reference/compiler-feedback.md) | reading remarks and assembly; a table from symptom to fix |
| [reference/loop-hints.md](reference/loop-hints.md) | choosing `AIE_*` pragmas, per-loop hints, global `-mllvm` flags |

Related skills: **measure-ii** (`measure_ii` and `variant_search` reports), **aie-kernel-perf-optimization** (where an
operator's time goes, restructurings for a loop at its bound, bank conflicts, program memory, numerics recipes),
**aie2p-coding** (architecture facts; its section 9 lists compiler crashes, miscompiles and `aie_api` traps).

## 1. Workflow for one loop

1. **Bound it** (`machine-model.md`). Per-slot and per-port op counts give ResMII, and dependence chains give RecMII.
   Count live values against the registers (5 `dm` accumulators, 12 `x` / `ex`, 8 `p`) and write the bound down. If
   the achieved II is already near it, change the algorithm (aie-kernel-perf-optimization "Restructurings"), not
   the syntax.
2. **Compile it where it will run.** Measure the real kernel file, not only a harness. A loop that pipelines alone can
   lose its schedule in the kernel it joins: a design's single `kernel.cc` holds every caller, so constants that one
   caller would propagate stay runtime values; an inlined walk can turn loop-carried; and the lock acquires and
   releases around a call are not part of the loop's schedule. A MAC loop at 98% of the MMUL in a harness ran at
   82-83% in its GEMM, and at 73% in the whole transformer block.
3. **Iterate on the compiler's output** (`compiler-feedback.md`, the **measure-ii** skill):
   - Use `ARTLITE_MEASURE_II=1` for an operator and `artlite.measure_ii.measure(path)` for a standalone `.cc`.
   - For variants of an operator's functions, use `python -m artlite.variant_search` (loop pragmas, text
     substitutions, replaced functions, operator parameters) instead of a throwaway script. It prints one table per
     loop with II, cycles, spills, stack, ops per slot and shared port, the post-pipeliner's failure reasons (`--why`)
     and NPU time (`--npu`).
   - For a loop far above its slot bound, don't try fixes one at a time. Generate the cross product in one
     `variant_search --variants FILE.py` run (dozens of variants compile in parallel): statement orders (e.g.
     interleaving accumulator chains), operand templates, the `operators.h` loop hints (`AIE_LOOP_REG_REWRITE_*`,
     `*_REALLOC`, `AIE_LOOP_NO_PRESCHEDULER`), outer-loop unrolls, pragmas, and `__restrict` on each pointer (Peano is
     finicky about it). Rank by cycles per call. One such sweep took the Q3_K decode loops from II 27 to 14 after
     single attempts had failed. Of the hints, `AIE_LOOP_REG_REWRITE_BASIC` helps when applied to individual loops,
     never file-wide (`loop-hints.md`).
4. **Verify**: bit-exact against the previous kernel when the arithmetic order is unchanged (otherwise the tolerance
   test plus a model-level metric such as KL), then the region's cycles per window on the NPU
   (aie-kernel-perf-optimization `reference/measuring.md`).

## 2. Rules for hot loops

- **Compile-time shapes**: render trip counts, strides and offsets as constants (Jinja). A runtime trip count is fine
  on an outer call loop, but not on the loop you want pipelined ("The loop structure is not supported"). Pad to a fixed
  trip count and mask the tail. A `const int` initialized from a runtime argument is still a runtime value. So is a
  constant argument of a `noinline` helper when other callers pass other values: a design's single `kernel.cc` holds
  every caller (in a decode overlay, every tile format's pages), whereas a harness with one caller propagates its
  constants and runs faster. Make such constants template arguments (`_k23sc8<NJ, CS, SS>`: 156 -> 76 cycles per call
  in the qwen35 8-slot design, making the UD-IQ1_M decode step 11% faster).
- **One function per hot loop, with its buffers as distinct `__restrict` parameters.** Pointers derived from one
  parameter or workspace (`ws + a`, `ws + b`, `ps = buf; po = buf;`) are not noalias even as `__restrict` locals: the
  pipeliner sees a loop-carried store -> load dependence (RecMII = the whole chain). GdnOut's loop over its tables and
  `y` in one workspace had RecMII equal to its 48-bundle body; as an `always_inline` helper with distinct parameters it
  reached II 14 (7713 -> 4565 cycles per call). An in-place pass got II 23 vs. 5. An in-place pass may take the same
  buffer twice if every element's store depends on its load. A store that does not (zeros after the read) may be
  scheduled before the load: store it through the load's own pointer (the 8-slot `xacc` zeroed its rows through a
  second pointer in the same bundle as their loads, and the logits changed from run to run).
- **DM-bank qualifiers** (`__aie_dm_resource_a/b/c/d`) go on every load pointer and must survive casts. They model bank
  conflicts and pick the load slot (`machine-model.md`). A qualifier is an address space, so an inline helper with a
  plain `T *` parameter casts it away and the loads become generic. Give helpers the qualified type or a deduced
  pointee type (`template <typename T> f(const T *p)`, as in `al::copy`), or hand the plain pointer to a block stream
  templated on the resource.
- **Width**: use 512-bit vectors or wider, and stores of at least 32 bits (sub-word stores are read-modify-write).
- **Nothing that splits the body**: no division or modulo (`__divsi3`, which signed power-of-two divides also call; use
  unsigned operands, shifts or `al::div_small`), no branches, no calls, and no scalar float math (soft-float calls).
  Use selects and loop fission instead. Keep fp32 values in vectors and extract a lane at the end.
- **Compile-time lane indices**: `extract<8>(j)`, `insert(j, ...)` or a shuffle with a runtime `j` compiles to a switch
  over all cases, and the loop stops pipelining. Unroll such loops fully (`AIE_LOOP_UNROLL_FULL`) or render the index.
  A Q extraction loop went from 2.83 to 1.29 ms with the same arithmetic, and a V-record builder's rolled
  `insert(r, ..)` went from ~26K to 478 cycles per 8-token group (II 14).
- **Walk pointers**: advance each stream pointer by a constant. Recomputing `base + i * stride` costs `mv` / scalar
  slots, and decoding a flat index costs `alu` slots (aie-kernel-perf-optimization `reference/restructurings.md` R8).
  Use separate load and store pointers, since a pointer used at both ends of an iteration stays live for the whole
  iteration. Keep at most ~6 live pointers (there are 8 `p` registers, including `sp`).
- **Flat indices into typed buffers**: Peano scales an array index once per access, so an index that several accesses
  share costs registers and cycles when each scales it into a multidimensional or struct-typed member (`q[h]`,
  `tile[i].x`). Index a flat member with an element offset (`x->iq.q + 128 * h`): Inkling's aq kept its 11 spills that
  way instead of 15, and the GEMV weight tiles stay byte offsets (typed: +4..16 cycles in Q4_K's tables kernel).
- **Register budget**: keep at most 4 accumulators live across a loop; the fifth `dm` holds transients for conversions
  and MMUL results. A 32-lane fp32 product (`vmul.f`, a bf16 `vmac.f`) writes a whole `dm` too. An `aie::accum`
  constant (e.g. a MAC's init value) also takes a `dm`, so prefer a `vector` constant with `aie::mac(acc, v, c)` where
  you can. A 64-lane bf16 vector takes two of the 12 `x` registers: an elementwise loop with four replicated coefficient
  vectors spilled at 64 lanes per step (II 26-30 per 64) and runs at II 8 per 32 lanes instead (sd15's GroupNorm rows).
- **Short conversion chains**: convert directly (`aie::to_float`, `accum<accfloat>(v).to_vector<bfloat16>()`), fold
  power-of-two scales into the SRS shift (`to_vector<T>(shift)`), and reduce in the native type before converting the
  scalar result.
- **Tables as worker `Buffer`s**: pass a LUT's coefficients as `Buffer(initial_value=...)` (`km.act(table_arg=True)`),
  and scratch space likewise (`docs/development.md`'s NPU pitfalls: no kernel statics). A static array also collides
  with L1 buffers pinned at fixed addresses (`pin_l1_buffers`), and a code page carries no data. A gather table needs
  two copies in two 16 KB regions (aie-kernel-perf-optimization `reference/bank-conflicts.md`).
- **Rounding**: set it in the entry before the first rounding operation (`docs/development.md` "NPU pitfalls"). The
  build's check warns only, and does not see the order: a bf16 split in a prologue that ran before the entry's
  `set_rounding` rounded to floor on each core's first tile.
- **Every name at namespace scope is `{{ p }}_...`** (`p = kernel_prefix(stem)`, AGENTS.md "Rules"), helpers included.
  The build names each definition by its code, so the operators of a library or fused ELF (one translation unit) share
  identical helpers and never collide. A helper renderer that several operators use renders under its own stem
  (`kmath`: `km`, `gemm.mac.MAC`), and a helper that differs only in constants can take them as template parameters
  (`mac<M, N>`), giving one definition for all callers. Keep templates and helpers out of `extern "C"` blocks.
- **`noinline` boundaries** cost a call, a return and argument moves (~10-20 cycles). Use one when a loop pipelines
  standalone but not inside a big function (II 64 / 111 inlined vs. 11 / 16), for a helper called from several places
  (one copy in program memory), when the inlined frame would blow the stack (an exact fp32 GELU inlined takes 7.3 KB),
  or to get a fresh noalias scope. Inlining a chain of big helpers back into the caller can be slower, as in the decode
  GEMV (aie-kernel-perf-optimization `reference/rejected.md`).
- **Trip-count hints are promises**: `AIE_LOOP_MIN_ITERATION_COUNT(N)` on a loop that runs fewer than N times computes
  garbage or hangs the dispatch (a hint of 8 on a loop of 6 caused a TDR). Give the true minimum (`loop-hints.md`).

## 3. Pipelining playbook

- **Two pipeliners.** Pre-RA (MachinePipeliner) plans an II that register allocation may then break with spills and
  moves; post-RA schedules real registers. `AIE_PREPARE_FOR_POSTPIPELINING` skips pre-RA. Try with and without it, and
  in two statement orders (the same values gave II 11 vs. 13; one GEMM MAC loop got II 41 without it and 60 with it).
- **The post-pipeliner searches II only up to 60** (`-aie-postpipeliner-maxii`, a flag for the whole file that has
  miscompiled spilling loops). No pragma or loop hint widens the window: a body whose II would be above 60 stays
  unpipelined (`AIE_TRY_INITIATION_INTERVAL(75)` on a loop with ResMII ~72 left it so). Split such a body (fission)
  or give it fewer operations per iteration; the pre-RA pipeliner skips every loop whose MII exceeds 27. Where
  neither is possible, `AIE_PREPARE_FOR_POSTPIPELINING` still pays: `gemm_q`'s pack of 11-row tiles in 4 slots (mv
  bound 70) kept 2 spills instead of 9 and took 13% fewer cycles a call.
- **Post-RA register rules.** Every value must be consumed within II cycles of its definition; the pipeliner never
  rotates a value through two registers and re-allocates only iteration-local values (it renames no `dm`). Therefore:
  - carry nothing in vector registers across iterations (no software prefetch into `x`), and hold nothing across the
    loop: store a result before it, not after (the prefill attentions' rescale held its 64-lane new maxima for a store
    after the loop: II 14, 8 once stored before it, `al::rescale`);
  - avoid variable pointer offsets (selects, index math): they need `m` / `r` registers that re-allocation cannot add;
  - make load / store independence provable (distinct `__restrict` parameters, section 2).
- **II above ResMII without spills?** Look for a shared port first: the post-pipeliner's ResMII counts slots only, so
  "out of resources" at every II up to the final one means a port is the bottleneck (`variant_search`'s `port` column,
  aie-kernel-perf-optimization R7). Then look for a loop-carried value, a pointer used at both ends of the iteration,
  or an unprovable memory dependence. Only then blame the register file (`machine-model.md` "Worked example": II
  42 -> 32).
- **Pop constant bfp16 operands instead of assembling them.** A panel built in the loop from a mantissa load and a
  constant exponent (`b.mantissa = load; b.exponent = e8(0x85)`) pins its `ex` register pair, and the next
  iteration's loads into the same `x` register wait for the MMUL that reads it (RecMII 33). The same panels stored as
  bfp16 blocks and popped from a `BIn` stream reach II 18, the floor set by the panel pushes (`decode/design.py`
  `_ohp`). Each assembled panel also writes its exponent with two moves (`mov el`, `mov eh`) on the move slot:
  Q5_K's `_q5k_mm` (17 panels at 5 exponents an iteration) is bound at II 30 by them, 25 with its h panels at one
  exponent.
- **Load loop-invariant constants that spill.** Masks or coefficients held in registers across a loop compete with the
  iteration's values: the compiler parks them in accumulator registers and moves them back every iteration (`vmov x,
  bmlh`). Stored as a small L1 table (two copies, walked with `add_2d_ptr` so that the loads cannot be hoisted), they
  become iteration-local loads on idle load slots: the Q3_K decode MMUL loop went from II 20 with 3 spills to II 13
  with none (`formats/q3k.py` `_q3k_mm`). Inlined into a large kernel, the walk itself can become a loop-carried
  pointer; an address that is constant but not provably so (`t + 32 * (j >> 30)` with `j` below 2^30:
  `operators/kmath/composite.situ_nd.cc.jinja`) keeps the loads in the iteration.
- **At most two bfp16 panel streams per loop** (there are 2 `lf` registers). A third `BIn` stream's load state is
  spilled and reloaded every iteration: three streams (Q, K hi, K lo) run at II 12 per d-block, whereas two loops of
  two streams each run at II 4. With K stored as [d-block][hi | lo] (one stream), a single loop pops each Q panel once
  for both halves: II 4 for 4 MMULs (R13). All of a stream's pops sit on one load slot, each with a `vlda.fill.512`
  that unrolling does not amortize (`machine-model.md`). That gives one panel per 2 cycles, so a loop whose MMULs
  each pop an operand is bound at 2 cycles per MMUL; reuse every popped panel for two or more MMULs (R13). Output
  streams behave the same way: the push / flush chain of one `BOut` bounds a loop that pushes two panels per
  iteration at II ~16-17 (slot bound 7), and two `BOut`s spilled their state (II 22).
- **Hold panels across a loop in 1-D arrays**: `BV P[2][4]` popped before a P V loop spilled a panel every iteration
  (II 13), whereas the same 8 panels held as four `BV x[2]` arrays reached II 8, the MMUL bound.
- **Chains**: a single long dependence chain (dequant -> scale -> MAC) has an II about equal to its latency. Unroll it
  2x into independent chains and pipeline post-RA (a fused dequant GEMV went from 14 cycles per group to 13 per two
  groups). 4x bodies exceed what the pipeliner handles (> ~70 bundles).
- **Output fusion**: compute several outputs that share a loaded operand in one loop (4 GEMV rows: II 4 vs. 3 per row)
  until accumulator pressure causes spills (8 rows did). An epilogue fused into a loop that is already near its
  register budget spills instead (a row maximum folded into Q K^T's epilogue).
- **`AIE_LOOP_IGNORE_MEM_DEPS` also drops the ordering of spills and reloads**: a spilling loop computed garbage with
  it. Use distinct `__restrict` parameters instead.
- **`AIE_TRY_INITIATION_INTERVAL(N)`** runs an exact search at N. It finds schedules the heuristics miss (`gemm_q`
  header copies II 9 -> 6, gather loops 40 -> 29 and 28 -> 21: `loop-hints.md`) and is useless below the bound.
- **Short trips**: a pipelined loop peels NS - 1 iterations into its prologue and epilogue, so for a few iterations
  the ramp can cost as much as the steady state.
- **Global flags** (`-aie-postpipeliner-maxii` etc.) apply to every loop in the kernel file and have miscompiled a
  spilling loop. Tune per loop instead (`loop-hints.md`).

## 4. Checklist for a loop

1. Bound computed and written down; achieved II compared against it.
2. Constant trip counts; a kernel entry name that encodes all template parameters; every namespace-scope helper
   prefixed too.
3. The loop in a separate function, with its buffers as distinct `__restrict` parameters; bank qualifiers on every
   load pointer.
4. No spills; stack within the Worker's `stack_size`; no switches, calls or branches in the body; no index math that a
   pointer walk can replace.
5. ≤ 4 live accumulators; no runtime lane indices; ≤ 2 panel streams; stores ≥ 32 bits; 512-bit vectors; aligned
   buffers.
6. Pre-RA vs. post-RA compared; variants generated and compiled in parallel; measured in the real kernel file.
7. Output bit-exact against the previous kernel (same arithmetic order), or tolerance + KL.
8. No kernel statics (tables included: use worker `Buffer`s); rounding set before the first rounding operation; no
   runtime-library arithmetic.

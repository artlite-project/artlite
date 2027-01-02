---
name: aie-kernel-loops
description: "Write AIE2P kernel loops that pipeline (Peano): source rules, bounds, pipeliners, pragmas, compiler feedback. Load before writing or changing any kernel loop, not only when optimizing, and when a loop spills, is not pipelined or runs above its bound."
---

# AIE2P kernel loops (Peano)

A loop that breaks one of the rules below usually loses more than any later tuning gains, and the same mistakes
recur in every new kernel. Read section 2 in full before writing a loop.

Reference files (read the one each step points to):

| file | read when |
|---|---|
| [reference/machine-model.md](reference/machine-model.md) | computing a loop's bound: slots, shared ports, registers, latencies, load-slot binding, a worked example |
| [reference/compiler-feedback.md](reference/compiler-feedback.md) | reading remarks and assembly; a table from symptom to fix |
| [reference/pipelining.md](reference/pipelining.md) | a loop above its bound, unpipelined or spilling: the two pipeliners, their register rules, shared ports, panel streams, chains |
| [reference/loop-hints.md](reference/loop-hints.md) | choosing `AIE_*` pragmas, per-loop hints, global `-mllvm` flags |

Related skills: **measure-ii** (`measure_ii` and `variant_search` reports), **aie-kernel-perf-optimization** (where an
operator's time goes, restructurings for a loop at its bound, bank conflicts, program memory, numerics recipes),
**aie2p-coding** (architecture facts; its section 9 lists compiler crashes and miscompiles).

Kernels use namespace `al` over Peano's intrinsics (`src/artlite/include/`, all headers through `operators.h`): its
types, naming and the one-op-per-register rule are in `docs/development.md` "Operators".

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
3. **Iterate on the compiler's output** (`pipelining.md`, `compiler-feedback.md`, the **measure-ii** skill):
   - Use `ARTLITE_MEASURE_II=1` for an operator and `artlite.measure_ii.measure(path)` for a standalone `.cc`.
   - For variants of an operator's functions, use `python -m artlite.variant_search` (loop pragmas, text
     substitutions, replaced functions, operator parameters) instead of a throwaway script. It prints one table per
     loop with II, cycles, spills, stack, ops per slot and shared port, the post-pipeliner's failure reasons (`--why`)
     and NPU time (`--npu`).
   - For a loop far above its slot bound, don't try fixes one at a time. Generate the cross product in one
     `variant_search --variants FILE.py` run (dozens of variants compile in parallel): statement orders (e.g.
     interleaving accumulator chains), operand templates, the `loops.h` loop hints (`AIE_TRY_INITIATION_INTERVAL`,
     `AIE_LOOP_SUBTREE_PRESSURE`, `AIE_LOOP_REG_REWRITE_*`, `*_REALLOC`, `AIE_LOOP_NO_PRESCHEDULER`), outer-loop
     unrolls, pragmas, and `__restrict` on each pointer (Peano is finicky about it). Rank by cycles per call. One such
     sweep took the Q3_K decode loops from II 27 to 14 after single attempts had failed. Of the hints, try an II target
     first, alone; the others per loop, never file-wide (`loop-hints.md`, "Which hint to try").
4. **Verify**: bit-exact against the previous kernel when the arithmetic order is unchanged (otherwise the tolerance
   test plus a model-level metric such as KL), then the region's cycles per window on the NPU
   (aie-kernel-perf-optimization `reference/measuring.md`).

## 2. Rules for hot loops

- **Compile-time shapes**: render trip counts, strides and offsets as constants (Jinja). A runtime trip count is fine on
  an outer call loop; on the loop you want pipelined the compiler assumes a single iteration, so no stages overlap,
  unless `AIE_LOOP_MIN_ITERATION_COUNT(n)` promises more. If such a loop converts bf16 to accfloat, it must also count by
  1 (`i < n / 16; i++`): Peano does not know that the conversion returns, so with `i += 16` or an end pointer (`p < end`)
  it finds no trip count and makes a plain branch loop, 12 cycles per iteration instead of 2 for a load, add and store.
  Better: pad to a fixed trip count and mask the tail. A `const int` initialized from a runtime argument is still a
  runtime value. So is a constant argument of a `noinline` helper when other callers pass other values: a design's single
  `kernel.cc` holds every caller (in a decode overlay, every tile format's pages), whereas a harness with one caller
  propagates its constants and runs faster. Make such constants template arguments (`_k23sc8<NJ, CS, SS>`: 156 -> 76
  cycles per call in the qwen35 8-slot design, making the UD-IQ1_M decode step 11% faster).
- **One function per hot loop, with its buffers as distinct `__restrict` parameters.** Pointers derived from one
  parameter or workspace (`ws + a`, `ws + b`, `ps = buf; po = buf;`) are not noalias even as `__restrict` locals: the
  pipeliner sees a loop-carried store -> load dependence (RecMII = the whole chain). GdnOut's loop over its tables and
  `y` in one workspace had RecMII equal to its 48-bundle body; as an `always_inline` helper with distinct parameters it
  reached II 10 per 32 lanes (2900 cycles per call). An in-place pass got II 23 vs. 5. An in-place pass may take the same
  buffer twice if every element's store depends on its load, and it should step two pointers: through one pointer
  variable the load and the store share a register, and its update after the store feeds the next iteration's load
  (HcMix's accumulator pass: II 27 with one pointer, 18 with `pl` and `ps`). A store that does not (zeros after the read) may be
  scheduled before the load: store it through the load's own pointer (the 8-slot `xacc` zeroed its rows through a
  second pointer in the same bundle as their loads, and the logits changed from run to run).
- **DM-bank qualifiers** (`__aie_dm_resource_a/b/c/d`) go on every load pointer and must survive casts. They model bank
  conflicts and pick the load slot (`machine-model.md`). A qualifier is an address space, so an inline helper with a
  plain `T *` parameter casts it away and the loads become generic. Give helpers the qualified type or a deduced
  pointee type (`template <typename T> f(const T *p)`, as in `al::copy`), or hand the plain pointer to a block stream
  templated on the resource.
- **Width**: use 512-bit vectors or wider, and stores of at least 32 bits (sub-word stores are read-modify-write).
- **Nothing that splits the body**: no division or modulo (`__divsi3`, `__modsi3`; a divide by a power of two compiles
  to shifts, a signed modulo by one still calls: use unsigned operands, a mask or `al::div_small`), no branches, no
  calls, and no scalar float math (soft-float calls). Use selects and loop fission instead. Keep fp32 values in vectors
  and extract a lane at the end.
- **Compile-time lane indices**: a constant index is free or one op. A run-time `j` costs a byte shift in
  `al::extract` (a piece smaller than a register, of one or two registers), a broadcast and a select in
  `v.insert(j, ...)` into one register, and a register operand in `al::slide_*` / `al::shuffle`. Whole registers picked
  by `j`, pieces of more than two registers and `insert` into several go through the stack (a store and a load per step).
  `al::extract<16>` or `<8>` of an `al::acc<64>` / `al::iacc<64>` compiles to a switch, and the loop stops pipelining.
  Unroll such loops fully (`AIE_LOOP_UNROLL_FULL`) or render the index.
- **Walk pointers**: advance each stream pointer by a constant. A short loop that walks can beat its unrolled form, whose
  independent chains the scheduler interleaves until they spill (IQ2's scales, 4 iterations of 2 conversions: unrolled 111
  cycles and 768 B of stack, rolled with walked pointers 99 and none). Recomputing `base + i * stride` costs `mv` / scalar
  slots, and decoding a flat index costs `alu` slots (aie-kernel-perf-optimization `reference/restructurings.md` R8).
  Use separate load and store pointers, since a pointer used at both ends of an iteration stays live for the whole
  iteration. Keep at most ~6 live pointers (there are 8 `p` registers, including `sp`). `add_2d_ptr(p, jump, n, count,
  inc)` adds `inc` n times, then once `jump` instead: the step from a row's last element (n + 1 a row) to the next row.
- **Flat indices into typed buffers**: Peano scales an array index once per access, so an index that several accesses
  share costs registers and cycles when each scales it into a multidimensional or struct-typed member (`q[h]`,
  `tile[i].x`). Index a flat member with an element offset (`x->iq.q + 128 * h`): Inkling's aq kept its 11 spills that
  way instead of 15, and the GEMV weight tiles stay byte offsets (typed: +4..16 cycles in Q4_K's tables kernel).
- **Register budget**: keep at most 4 accumulators live across a loop; the fifth `dm` holds transients for conversions
  and MMUL results. A 32-lane fp32 product (`vmul.f`, a bf16 `vmac.f`) writes a whole `dm` too. An `al::acc`
  constant (e.g. a MAC's init value) also takes a `dm`, so prefer a vector constant with `al::mac(acc, v, c)` where
  you can. A 64-lane bf16 vector takes two of the 12 `x` registers: an elementwise loop with four replicated coefficient
  vectors spilled at 64 lanes per step (II 26-30 per 64) and runs at II 8 per 32 lanes instead (sd15's GroupNorm rows).
- **Short conversion chains**: convert directly (`al::to_bf16(v)`), fold a power-of-two
  divide into the SRS shift of a narrowing conversion (`al::srs<T>(acc, shift)`), and reduce in the native
  type before converting the scalar result.
- **Tables as worker `Buffer`s**: pass a LUT's coefficients as `Buffer(initial_value=...)` (`km.act(table_arg=True)`),
  and scratch space likewise (`docs/development.md`'s NPU pitfalls: no kernel statics). A static array also collides
  with L1 buffers pinned at fixed addresses (`pin_l1_buffers`), and a code page carries no data. A gather table needs
  two copies in two 16 KB regions (aie-kernel-perf-optimization `reference/bank-conflicts.md`).
- **Rounding**: set it in the entry before the first rounding operation (`docs/development.md` "NPU pitfalls"). The
  build's check warns only, and does not see the order: a bf16 split in a prologue that ran before the entry's
  `set_rnd` rounded to floor on each core's first tile.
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

## 3. Checklist for a loop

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

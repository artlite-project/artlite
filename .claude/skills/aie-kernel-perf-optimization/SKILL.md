---
name: aie-kernel-perf-optimization
description: Make AIE2P (NPU2) operators, designs and models' programs fast in Artlite once they work. Use before optimizing an operator or a model's program, when an operator is slower than its bound or its schedule, or when a core's program memory overflows. Covers finding where the time goes on the NPU (ablations inside the real design, per-core event windows and stall counters, the schedule ledger's ranking, timing hygiene), proven restructurings for a loop at its bound (accumulators in registers, independent MMUL chains, loop fission, LUT math, arithmetic on the MMUL, dequantization on the vector unit, flash attention, neighbour cores sharing work), memory stalls and L1 bank placement, data-movement levers and rates (DDR, ports, broadcasts, task and design-switch costs), program memory and code pages, numerics recipes (fp32 via bf16, exp2 / SiLU / GELU, bfp16 precision) and rejected ideas. The source rules and pipelining of a kernel loop are in aie-kernel-loops; host-built transactions are in npu-overlay.
---

# AIE2P kernel performance (Peano)

Reference files (read the one each step points to):

| file | read when |
|---|---|
| [reference/measuring.md](reference/measuring.md) | timing a region on the NPU: hygiene, ablations, event windows, core / memory-module counters (also in host-built transactions), reading L1 |
| [reference/restructurings.md](reference/restructurings.md) | applying a restructuring of section 2: the case studies and their numbers |
| [reference/numerics.md](reference/numerics.md) | fp32 via bf16 splits, exp2 / SiLU / GELU recipes, bfp16 precision, rounding, accuracy studies |
| [reference/bank-conflicts.md](reference/bank-conflicts.md) | memory stalls: the DM regions and banks, lookup-table copies, finding the conflicting region, placement, case studies |
| [reference/data-movement.md](reference/data-movement.md) | a DMA-bound operator: port and DDR rates, layouts, broadcasts, BD limits, task costs, overlays, libraries |
| [reference/rejected.md](reference/rejected.md) | before trying an idea: what was measured and did not help |

Related skills: **aie-kernel-loops** (the source rules every kernel loop follows, bounding a loop, the pipeliners,
loop hints, compiler feedback), **npu-overlay** (host-built transactions: push order, fences, BD reuse),
**measure-ii** (`measure_ii` and `variant_search` reports), **profiling** (counters of compiled operators),
**aie2p-coding** (architecture facts and DMA limits; section 9 covers compiler crashes, miscompiles and `aie_api`
traps).

## 1. Workflow

1. **Find where the time goes on the NPU** (`measuring.md`), in this order: the counters, then an ablation of the
   candidate in place, and only then the compiler (step 2). Kernel II is irrelevant until both say the piece is
   compute-bound and worth its time.
   - Rank by share from the counters before optimizing anything. An overlay's step: each phase's time over its bytes
     (`python -m artlite.timeline`). A library program: per operator kind (drop its items from the program) and per
     design switch (`data-movement.md` "Overlays, libraries and fused ELFs"); `python -m tests.schedule_ledger rank
     APP` (no NPU) ranks a prefill chunk's kinds by the static cycles of their busiest cores, and its loops by weight
     and by slack (II above the resource bound). A loop already at its bound only gets faster with fewer operations; a
     loop with no weight does not move the model. A kernel with unmarked branches (the attention cores) counts its
     longest path there, an upper bound, with the busiest cores' shortest paths beside it (measure-ii skill, "Paths");
     the decode overlays have no static weights (`measuring.md`, calls).
   - In a phase that runs over, read its shim channels' stall counters (starved: DDR or the port is the bound;
     backpressured: the array does not take the words) and each core's busy time and lock stall. They settle most
     "why does it wait" questions at once: on Qwen4's 8-slot HC up phase, handshake micro-benchmarks, page-request
     counts and NOP ablations explain none of its waits; its shim X channel's starvation does (each column reads all
     8 columns' partials, 45 MB a step).
   - Ablate the candidate: build variants with one piece compiled out (a loop's compute, a phase, or the whole kernel,
     which gives the DMA floor) inside the real design (library program, overlay), not standalone. Full minus ablated
     is that piece's cost in context, and the bound of any work on it. Skip a candidate whose bound is under 0.5% of
     the step (or of the operator's time): Qwen4's 8-slot HC mix, an unpipelined loop, holds ~0.4 ms of an 88 ms step,
     and its pipelined fissions cost more than the loop. Ablate through a parameter or a replaced method of the
     operator's class: patching a module global (a slot's `formats.SOURCES` entry, a template) keeps the render
     manifest's key, so the build reruns unpatched (`render_cache.py`).
   - Count per core: put `event0()` / `event1()` around one region, then read the cycles in the region, the window
     count, lock stalls, memory stalls and the memory module's bank conflicts. Comparing cycles per window with the
     static schedule reveals memory stalls; lock stalls show time spent waiting for data.
   - Classify:
     - DMA-bound (an empty kernel takes about as long as the full one, and lock stalls dominate): `data-movement.md`.
     - Compute-bound: step 2.
     - Slower than its schedule: memory stalls, section 3.
     - Pieces that add up (full ≈ floor + each piece's ablation): the stages do not overlap, so shrinking one saves only
       that stage's share (`measuring.md` "Ablations").
2. **Make the hot loop fast** with the **aie-kernel-loops** skill: its bound, the source rules, the measure_ii /
   variant_search iteration and the pipelining playbook. If the achieved II is already near the bound, change the
   algorithm (section 2), not the syntax. Compiler work (the post-pipeliner's reasons, llvm-aie's debug output) is
   for a loop whose ablation passed step 1.
3. **Verify on hardware**, in this order:
   1. bit-exact against the previous kernel when the arithmetic order is unchanged (otherwise the tolerance test plus
      a model-level metric such as KL);
   2. the region's cycles per window;
   3. end to end (`measuring.md` "Timing hygiene"): one process per variant, processes alternated (A B A B ...),
      medians and p10 over several reps on an idle CPU. Compare host-side variants (transactions) A / B within one
      process.

**Clock: 1.81 GHz** in turbo, under any load: seconds = cycles / 1.81e9. A window's counted cycles are its schedule
plus stall cycles (memory, lock, stream), and the stall counters account for the difference exactly. When end-to-end
time exceeds busy cycles / 1.81 GHz, look for the stalls, the waits outside the windows or the DMA floor; never fit a
multiplier. During a dispatch the counters count every cycle in any power mode; only a window that spans dispatches
needs turbo (`measuring.md` "Which counters").

## 2. Restructurings that worked

Pick one based on the symptom; `restructurings.md` has each case study with its numbers.

- **R1 Accumulators in registers across the reduction**: a loop that loads, updates and stores an L1 output every
  group, or spills, runs 20-30% above its schedule with bank conflicts. Reorder it so that fewer outputs are live and
  they stay in accumulators for the whole reduction, even if an operand has to be rebuilt twice (II 56 -> 21, memory
  stall 7.25 -> 0.24 ms).
- **R2 Pop the reused operand once and run two independent MMUL chains**: one accumulator chain issues at best every 3
  cycles, so alternate two or more accumulators over blocks (P·V 2155 -> 1344 cycles per object; the gemm MAC loop's 4
  staggered chains reach II 32 = ResMII).
- **R3 Long elementwise chains** (fp32 is emulated and latency-bound, so these never pipeline): use a gather LUT or a
  short bf16 polynomial, identities without cancellation, fp32 only where it matters, both branches followed by one
  select, `x` passed twice, and loop fission (GELU 622 -> 223 cycles per 32 lanes; recipes in `numerics.md`).
- **R4 Arithmetic on the MMUL**: exact-integer weight panels with the scale applied once per group, identity panels to
  read values, panels of ones for row sums, the exact hi / lo split against `-I`, and affine dequantization as diagonal
  panels.
- **R5 Dequantizing on the vector unit**: put quantization groups on lanes, apply offsets through the bf16 exponent
  (`0x43` zips), assemble split codes in the integer domain before a single zip, read back one upshift per shift,
  budget by the `mv` slot, and count the GEMV's own DMA as a source of stalls.
- **R6 Per-lane scales of small sub-blocks**: use `broadcast_elem_128` + two 8x8 transposes instead of zips
  (II 44 -> 29), keep scales in the MMUL's lane order, and split a spilling dequantization by fission (750 -> 590
  cycles per 64 rows).
- **R7 Port-bound loops** (shuffles and panel pushes share `L_RM_PORT`): reduce rows of 8 in the transposed layout
  (`al::row8_max` / `row8_sum`: 14 -> 8 mv ops), use broadcast + transpose expansions, build 128-bit repeats with
  `grow_replicate` of a load or `al::bcst128` of a register's piece (not `concat` chains, which cost a `vshift` each),
  assemble vectors from 128-bit pieces with `al::concat` / `al::load_rows` (not `aie::concat` / `insert`), and
  transpose bytes before the arithmetic (II 46 -> 40; a Q4_K header 2246 -> 920 cycles).
- **R8 Pointer walks instead of index math** (`add_3d_ptr` walks: II 46 -> 30 with no `alu` ops), nests flattened into
  one walked loop (1227 -> 810 cycles), one walked pointer per stream of a 1-D loop (II 10 -> 2), and small scalar
  gathers unrolled to constant offsets (4660 -> 281 cycles).
- **R9 Batch small calls and fill the lanes**: do scalar-like math once for all panels, run independent small
  reductions in one call, handle two heads per call, process two blocks per iteration of a RecMII-bound loop, and run
  a tile's epilogue on its own rows in one call.
- **R10 Sequential recurrences** (the GDN scan): process them chunkwise (WY / UT form) with 16 tokens per state read
  and write, run the state products and the update on the MMUL, and solve within a chunk in fp32 by 8-token blocks (a
  1B chunk's scan 70 -> 24 ms). A decode step's tokens work the same way: one pass per state panel at any S (~690
  cycles vs. ~6000 token by token at S 8); the grouping of a step's tokens then shows only at the rounding level.
- **R11 Several tokens per decode step**: a DMA-bound step of S tokens costs about as much as one (tokens on the
  MMUL's A rows, inputs interleaved per 8-element block, recurrent state replayed instead of snapshotted). Past 4
  tokens, the A rows hold single bfp16 `x`, Q and P instead of hi + lo (`decode.gemv`, `decode.attn256`'s "One
  pass"), and a core's per-slot arrays outgrow L1: put what only cold code touches into a neighbour's memory
  (`decode.design`'s "Designs of 8 slots": slots 4-7's residual goes to the helper core's memory, and the helper's
  scratch goes to the GDN core's).
- **R12 Neighbour cores sharing derived data** through shared memory (GemmQ's dequantization pairs: 980 -> ~800 cycles
  per k-tile, making the 9B prefill chunk 7% faster).
- **R13 Flash attention with several query heads per core**: use at most two panel streams per loop (the memtile
  interleaves the rest), and use every pop for as many MMULs as the accumulators allow (two row panels x two records
  reaches the MMUL bound). Run P V over pairs of row blocks with both of its streams on one load slot (the other slot
  takes `o`'s loads). Run the softmax in pipelined passes with no per-lane constants, with its range reduction in the
  score loop's epilogue. Keep `o` in two copies one region apart, and move rare paths out of line (88 -> 15.1 ms per
  layer; qwen35 1B 9.95 -> 4.95 ms; LFM3 11.4 -> 9.6 ms).
- **R14 Weight panels from gathers** (IQ3_XXS's grid, IQ3_S's grid, IQ4's value pairs): upshift indices into an
  accumulator on the load, load the masks for several panels with one vector load, keep FIFOs out of the gather loop,
  use a lossless re-encoding that removes decode steps, and move the MMUL into a separate loop (4596 -> ~2300 cycles
  per half tile). Order 16-bit entries with one `T16_16x4_lo` shuffle, apply a 9th index bit on the MMUL from
  precomputed bytes, count the stores against the `QEY_RS` port they share with the gathers, and build compacted rows
  from constant windows (enough records per iteration that every shift is a constant).

## 3. Memory stalls and L1 placement

- **Signature**: cycles per window above the static schedule, MEMORY_STALL (event 23) inside the window, and
  `CONFLICT_DM_BANK_*` (events 77-84) high on one pair.
- **Fixes, in this order**:
  1. keep values in registers instead of L1 (R1);
  2. put the hot loop's streams in different 16 KB regions (`pin_l1_buffers`, `Buffer(mem_bank=)`), including a lookup
     table's two copies;
  3. place DMA-written buffers next to buffers that only a cold loop reads.
- `reference/bank-conflicts.md` covers the region model, the gather rule, finding the conflicting region, the placement
  tools and the case studies (C tiles, objects read in two parts, annotations as hints, more streams than regions).

## 4. Data-movement levers (rates and details: `data-movement.md`)

- **Re-reads cost DDR bandwidth** (the NPU path has no system cache): broadcast what every column needs, process more
  tokens per weight pass (GemmQ 32 -> 64 tokens per core row made GEMMs 15-26% faster; several tokens per decode step,
  R11), and run more queries per pass over a KV cache (Llama 3B prefill attention 32 -> 64: 25% faster).
- **When two cores need the same stream, split it rather than broadcast it** once a core's stream or compute becomes
  the bottleneck (decode attention at long context): each core takes half the positions, and the two merge partial
  softmax results. Once a core can no longer hold all the rows in one pass, broadcasting wins instead: both cores read
  one broadcast stream, each taking half the rows (R13's "One pass"). Four cores can combine both approaches: two
  halves, each splitting the positions, on two streams (R13's "chain's halves").
- **A broadcast is bounded by each consumer's input port** (8 B / cycle): feed each core on both of its input channels
  (two streams, each carrying half of every object), which made Gemma's full attention 41% faster.
- **Read every byte once**: fixed-size gather units waste bytes when a part is smaller (a 1 KB tile header in a 4 KB
  unit reads 1.33x the bytes), so group the small parts (`GemmQOperator.hg`). In long-K GEMMs, K parts keep the A
  strip resident in the memtile (`plan_phase(k_part=)`).
- **Queue depth, not BD count, limits a shim channel**: at most 4 tasks can be queued, and rolling retirement
  (`Sequence`) keeps the queue full. The order of the pushes decides whether a transaction deadlocks (the
  **npu-overlay** skill).
- **Deep memtile FIFOs**: a BD per object runs out of BD ids (24 per channel parity); a contiguous pool walked by one
  BD a side (`l1_layout.walk_pools`) takes any depth the memtile's bytes allow. Deeper FIFOs do not help a DMA-bound
  operator; they help a weight stream whose consumer pauses (a decode step: `data-movement.md`).
- **Design switches**: every change of design in a library program costs a reset and a reconfiguration (~80-90 µs).
  Count them per layer, and where it fits, prefer one design whose workers run every phase.

## 5. Program memory

Each core has 16 KB for the startup code (144 B), the Worker's control code (`core_<col>_<row>`, which aiecc generates
from the IRON program: 2.8-5 KB on a decode overlay's main core), and every kernel function its entry kernels reach. An overflow shows up
as "section '.text' will not fit in region 'program'" at link time, or `_XAie_LoadProgMemSection: Overflow of program
memory` at load time, and a page that does not fit as `paging.link`'s error with the page's functions by size.
`python -m tests.program_memory APP [--row R] [--design NAME]` (no NPU; seconds on a built app) shows where an app's
program memory goes: per design and core row its resident code, a paged core's slot and each page's bytes, room and
entries (optional ones `paging.link` dropped too), the functions by size and the deepest stack chain with page entries;
`--all --below 512` lists the full rows of every app. The schedule ledger's core rows keep a paged core's slot, page
bytes and dropped entries, so `record` reports a page that grew or an entry that dropped. Before linking, walk the
kernel object's call graph from the core's entry kernels (calls are relocations to function symbols in
`llvm-objdump -dr`; sizes come from `llvm-nm -S`). Rank variants by the core's bytes and cycles in one
`variant_search` run. Where a decode overlay feature's code goes (resident, an entry of a format's page, a page of its
own) is `decode/pages.py`'s placement rule.

Levers that worked (1.1 KB saved on the decode overlay's main core):
- **Worker loops**: use IRON's `range_` (aiecc narrows its counter to i32 when the bound is a constant or read from a
  buffer; an index counter costs two registers and a carry per loop), `design.range32` for a body that computes with
  the i32 induction variable, and `forever_()` with `Worker(while_true=False)` for a core's infinite loop
  (`scf.while(true)` with no counter saves 48-192 B per core, and 816 B on a small core whose counted loop LLVM had
  unrolled). Together, i32 loops and `while_true=False` took 624 B off the decode main core. opt fully unrolls a
  constant-trip worker loop to drop the rotation of the FIFO objects' pointers (+800 B for the 32 panels of the Qwen
  decode GDN core); `range32(n, unroll=False)` keeps such a loop rolled. A global cap on unrolling cost the Gemma
  prefill 22% instead, because other cores' unrolled loops are hot. The cores' llc runs with
  `--enable-aie-zol-without-minitercount=false` (`operators/toolchain.py` `CORE_LLC_FLAGS`, aiecc `-Xllc`); otherwise
  loops without a known minimum trip count (FIFO skip loops) would become zero-overhead loops padded with NOP bundles
  (~180 B each). aiecc's `-Xopt=<arg>` reaches the cores' opt (`-opt-bisect-limit=<n>`, `-opt-disable=<passes>`) to
  find which pass grows a core.
- **Code per core**: render a shared function per core with only that core's cases; use one kernel entry per operation
  and fold small end-of-phase work into the last call of an existing kernel (every kernel call also adds Worker
  control code). A Python helper called twice in the IRON program inlines its loops twice, each call all of them: pass
  a call site's case as a Python flag so that it emits only the loops it runs (`decode.design`'s `emits(msg=False)`
  where no M object can be pending: 304 B). Split the work between
  neighbour cores by kind (one core builds the input panels, the other computes and keeps the outputs).
- **Smaller functions**: move shared helpers out of line (`noinline`). Apply `minsize` to cold dispatchers, rolled
  (`AIE_LOOP_NO_UNROLL`) call loops and copies, deciding per function by compiling the kernels alone without linking.
  On a GDN core's constants and transposes it saved 130 B each; on its gate helpers and the scan's copy kernels it saved
  nothing or grew them, and an unrolled solve grew by 32 B, so split such code across ops or cores instead. `minsize`
  turns loop rotation off: a `for` loop stays two blocks (its test at the top, with the delay slots of its `jnz` and of
  the jump into it left empty) and gets no ZOL, costing ~7 more cycles per iteration. When a loop's ZOL is too big
  (post-pipelined, or a short body padded to the ZOL's 112 B from setup to loop end), use
  `AIE_LOOP_HINT(enable-aie-hardware-loops, 0)` without `minsize` instead (`gout`, `norm_rope`, `gmax`). A minimum trip
  count no longer keeps a loop out of hardware loops, but `AIE_LOOP_MIN_ITERATION_COUNT(1)` on a runtime count still
  drops its zero-trip guard (32 B in `gmax`). The result has no hardware loop, a single block, and `jnz` delay slots
  filled from the body, so it is both smaller and faster than `minsize`. Give a constant loop of 2-4 trips that Peano
  left rolled (a pipelined ZOL: aie-kernel-loops `loop-hints.md`) `AIE_LOOP_UNROLL_FULL`; this saved 160 B and 21
  cycles on the MoE `collect`'s partial sums. Use vector compares against a lane-index table instead of 64-bit mask
  arithmetic. Use runtime parameters instead of template instances, since each instance is a copy: one dequantization
  routine with a runtime sub-block shift (`shuffle_down` of a short vector by a runtime amount, then `filter_even`)
  replaces one instance per sub-block. A table activation (`km.act`) is both smaller and faster than a polynomial
  chain. A function whose constants outlive a call spills them (aie2p-coding section 9, "Constants live from a
  function's entry"): build them late, or share the callees out of line (the GDN core's softplus and sigmoid call one
  e^(-|x|) and one reciprocal, `gdn_math`'s `softplus_s`).
- Avoid runtime-library arithmetic (`checks.py` warns when a kernel calls it).
- **Pages: code the cores load themselves** (`operators/paging.py`, whose docstring lists the hazards and their guards;
  used by every overlay: `docs/paging.md`). A core keeps resident code (aiecc's link of the core) plus pages holding what only a
  page's entries reach. Each page is linked at the slot from a copy of `kernel.o` with the page's sections renamed; the
  slot starts at the resident end (`_main_init`, the crt's startup code, is linked last). On every core, `paging.link`
  checks that the resident code and data match aiecc's, that each page fits within 16 KB, that pages hold no data, that
  no page reaches the pager, and that the stack covers the entries. Every core's kernels must lie at the same
  addresses behind its control code (`core_<col>_<row>`, which is linked first), so a per-core constant that one core
  can fold (column 0's index 0) changes that core's control-code size (decode overlays pass COLS + the column instead).
  The core triggers a page and sleeps on its wake lock in one resident function, and enters page code through the
  pager's state words. With self-DMA (the vision overlay places the page in two B slots of its input stream, and its
  MM2S 1 writes into its own TileControl), loading runs at ~2.4 B / cycle of slots, i.e. 2.7 µs for two 5760-B slots
  regardless of the code; the host knows each row's role and places the page before the op that needs it. With a
  memtile (the core's request packet pushes a page BD on a dedicated memtile MM2S channel), loading takes 86 cycles +
  ~0.39 µs per KB of code, with at most 4 cores per channel. The memtile's store and BDs must be reloaded after another
  hardware context has run and after a pause in which the NPU may have powered down (`OverlayDevice.set_prologue`:
  0.3 ms). Anything else a design keeps on the array across dispatches needs the same treatment: Linux suspends the
  idle device after 5 s, and a resume restores only its configuration. Decode overlays page the tile formats a main core
  cannot hold (`decode.model.paged_formats`: of four, all but the one with the most bytes; Llama 3B Q3_K_M, a few
  loads per step, 2.4 KB freed on the main core). Each page also takes one memtile BD per core half, next to the
  A FIFO's BDs in the same half. When a slot runs short of BDs or room, formats can share a page (`PAGE_GROUPS`:
  Inkling's BFP16 + Q8_0, with its A FIFO 2 objects deeper and no loads between them), and compact kernels can fill a
  short slot (`gemv.render(compact=)`: for each format, the unpipelined loops with the fewest cycles per byte; Q5_K
  takes 608 B for ~20% of its half tile, still under the tile's DMA time). Put a rarely used epilogue in the page of the
  role that runs before it (sd15's GEGLU in the LayerNorm page took 1.7 KB off the resident code). The vision overlay's
  pages hold 7296 B (16 KB minus its 9088-B resident code; read sizes with
  `llvm-readelf -S design.mlir.prj/page_0_2_<role>.elf`, `.ptxt`). Each overlay's room follows from its own resident
  code and page slots (the DiT overlay's pages, two B slots of its stream, hold ~12 KB: `dit.core`), so count a
  planned command kind's code against it before writing the kind (`paging.link` refuses a page that does not fit). A
  feature for a full role goes into a separate role (a template instance of the role's code with the feature on and
  its unused paths off, as in role g), not into a helper the roles share, which grows every page that reaches it
  (+192 B in four pages). Per-element math that a consumer needs (LFM3's attention gate, 1 / sigmoid) goes into the
  epilogue of its producer GEMM (a page with room), leaving the consumer a multiply. A page's constant tables must be
  resident, kept alive by a read in resident code that only the paging cores run (`gemv`'s `_keep`): `retain` would
  keep the section in the link of every core of the design, and an 8-slot qwen35 design's attention core had no 1.6 KB
  to spare.
- After a toolchain update, compare each core's `core_<col>_<row>` size with the previous build's.

Rejected size levers: `rejected.md` "Program memory".

## 6. Review checklist

1. Bottleneck identified on the NPU before kernel or compiler work: the phase's counters, then the candidate's
   ablation inside the real design; a candidate under 0.5% of the step skipped.
2. Each hot loop passes the **aie-kernel-loops** checklist; cycles per window compared against the schedule.
3. Data arrives in pop order; DMA-written buffers are not in the hot loop's banks.
4. Output bit-exact against the previous kernel (same arithmetic order), or tolerance + KL.
5. Each core within its program memory (and each page within its slot); no runtime-library arithmetic.
6. End-to-end gain measured in alternated processes on an idle CPU.

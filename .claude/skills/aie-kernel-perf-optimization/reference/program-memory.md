# Program memory: the levers

SKILL.md section 5 has the budget, the symptoms and how to see where an app's program memory goes.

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
  used by every overlay: `docs/paging.md`). A core keeps resident code (aiecc's link of the core) plus pages holding
  what only a page's entries reach. Each page is linked at the slot from a copy of `kernel.o` with the page's sections
  renamed; the slot starts at the resident end (`_main_init`, the crt's startup code, is linked last). On every core,
  `paging.link` checks that the resident code and data match aiecc's, that each page fits within 16 KB, that pages hold
  no data, that no page reaches the pager, and that the stack covers the entries. Every core's kernels must lie at the
  same addresses behind its control code (`core_<col>_<row>`, which is linked first), so a per-core constant that one
  core can fold (column 0's index 0) changes that core's control-code size (decode overlays pass COLS + the column
  instead). The core triggers a page and sleeps on its wake lock in one resident function, and enters page code through
  the pager's state words. With self-DMA (the vision overlay places the page in two B slots of its input stream, and its
  MM2S 1 writes into its own TileControl), loading runs at ~2.4 B / cycle of slots, i.e. 2.7 µs for two 5760-B slots
  regardless of the code; the host knows each row's role and places the page before the op that needs it. With a memtile
  (the core's request packet pushes a page BD on a dedicated memtile MM2S channel), loading takes 86 cycles + ~0.39 µs
  per KB of code, with at most 4 cores per channel. The memtile's store and BDs must be reloaded after another hardware
  context has run and after a pause in which the NPU may have powered down (`OverlayDevice.set_prologue`: 0.3 ms).
  Anything else a design keeps on the array across dispatches needs the same treatment: Linux suspends the idle device
  after 5 s, and a resume restores only its configuration. Decode overlays page the tile formats a main core cannot hold
  (`decode.model.paged_formats`: of four, all but the one with the most bytes; Llama 3B Q3_K_M, a few loads per step,
  2.4 KB freed on the main core). Each page also takes one memtile BD per core half, next to the A FIFO's BDs in the
  same half. When a slot runs short of BDs or room, formats can share a page (`PAGE_GROUPS`: Inkling's BFP16 + Q8_0,
  with its A FIFO 2 objects deeper and no loads between them), and compact kernels can fill a short slot
  (`gemv.render(compact=)`: for each format, the unpipelined loops with the fewest cycles per byte; Q5_K takes 608 B for
  ~20% of its half tile, still under the tile's DMA time). Put a rarely used epilogue in the page of the role that runs
  before it (sd15's GEGLU in the LayerNorm page took 1.7 KB off the resident code). The vision overlay's pages hold 7296
  B (16 KB minus its 9088-B resident code; read sizes with `llvm-readelf -S` on `pages/page_0_2_<role>.elf`, after `zstd -d`,
  `.ptxt`). Each overlay's room follows from its own resident code and page slots (the DiT overlay's pages, two B slots
  of its stream, hold ~12 KB: `dit.core`), so count a planned command kind's code against it before writing the kind
  (`paging.link` refuses a page that does not fit). A feature for a full role goes into a separate role (a template
  instance of the role's code with the feature on and its unused paths off, as in role g), not into a helper the roles
  share, which grows every page that reaches it (+192 B in four pages). Per-element math that a consumer needs (LFM3's
  attention gate, 1 / sigmoid) goes into the epilogue of its producer GEMM (a page with room), leaving the consumer a
  multiply. A page's constant tables must be resident, kept alive by a read in resident code that only the paging cores
  run (`gemv`'s `_keep`): `retain` would keep the section in the link of every core of the design, and an 8-slot qwen35
  design's attention core had no 1.6 KB to spare.

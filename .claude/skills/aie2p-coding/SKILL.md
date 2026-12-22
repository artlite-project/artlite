---
name: aie2p-coding
description: "AIE2P (NPU2) facts and limits for writing Artlite kernels and array designs: tiles, memory, vector and MMUL shapes, DMA / BD / ObjectFifo limits, Peano and aie_api traps, stack. Use when writing or debugging a kernel or design, choosing tile sizes or layouts, or when a compile crashes or a kernel returns wrong values."
---

# AIE2P coding reference

What the AIE2P array is and what breaks on it. Each point names its source: AMD manuals by number (AM027: AIE-ML v2
architecture, AM029: its register reference), mlir-aie / llvm-aie paths relative to their checkouts
(`docs/development.md` "References"), papers by title, or "measured" (on this machine).

Related skills: **aie-kernel-loops** (every kernel loop's source rules), **npu-overlay** (host-built transactions),
**npu-debugging** (a hang or wrong output), **aie-kernel-perf-optimization** (making operators fast), **measure-ii**
(loop schedules), **profiling** (counters).

[ATB] and [GEMM-gen] tag the two GEMM papers (`reference/papers.md`).

## 1. Architecture identity

- Internal name `aie2p` == NPU2 == XDNA2. Every chip below has the same 8-column array, rated at 50-60 TOPS (the driver
  computes 4096 x 8 columns x H-clock, which gives 59 TOPS at 1.8 GHz). Strix Point, Krackan and Strix Halo share one
  DPM table (H-clock up to 1800 MHz: xdna-driver's npu4 / npu5 / npu6 all use the table in `npu4_regs.c`). They differ
  in the memory bus and in the NPU's path to it (section 4). [AMD product pages; xdna-driver `amdxdna_pci_drv.c`]

  | chip | parts | memory | PCI `1022:17f0` revision (driver table, firmware dir) |
  |---|---|---|---|
  | Strix Point | Ryzen AI 9 HX 375 / HX 370 / 365 | 128-bit LPDDR5X-8000 / DDR5-5600 | 0x10 (npu4, `17f0_10`) |
  | Krackan Point | Ryzen AI 7 350, Ryzen AI 5 340 / 330 | 128-bit LPDDR5X-8000 / DDR5-5600 | 0x20 in the tables (npu6, `17f0_10`) |
  | Strix Halo | Ryzen AI Max / Max+ 385-395 (PRO 380: 128-bit) | 256-bit LPDDR5X-8000, 256 GB/s | 0x11 (npu5, `17f0_11`) |
  | Gorgon Point | Ryzen AI 400 (HX 475 / 470, AI 7 450, AI 5 430; 450G desktop) | 128-bit LPDDR5X-8533 / DDR5-5600 | |
  | Gorgon Halo | Ryzen AI Max+ PRO 495 / 485 | 256-bit LPDDR5X-8533 | (Linux 7.4) |

  Also XDNA 2: Ryzen AI Z2 Extreme (handheld) and Ryzen AI Embedded P100. Boards that share a PCI revision can only be
  told apart by the firmware's revision query (STXA, STXB, KRK1, KRK2, HALO, GPT1-3: xdna-driver `aie2_msg_priv.h`;
  sysfs `vbnv`). Versal AI Edge Gen 2 also has AIE-ML v2 tiles, but behind a NoC, and is not Artlite's target.
- Peano target: `--target=aie2p-none-unknown-elf`. [`src/artlite/operators/toolchain.py` (`AIE_TARGET`)]
- Physical array (mlir-aie `NPU2TargetModel`): 1 shim row + 1 memory-tile row + 4 compute rows = 6 rows by 8 columns,
  giving 32 compute cores, 8 memory tiles and 8 shim tiles. [`include/aie/Dialect/AIE/IR/AIETargetModel.h`, ATB]
- The same header also defines a `VirtualizedNPU2TargetModel` that runs on fewer columns; check the device name against
  the physical board. [`AIETargetModel.h`]

## 2. Compute tile micro-architecture

- VLIW / SIMD vector processor with a 7-way VLIW instruction schedule. [AM027, ATB]
- Data memory per tile: **64 KB** (`getLocalMemorySize = 0x00010000`), shared by ObjectFifos, BSS and stack; leave
  headroom. [AM027, `AIETargetModel.h`]
- Banks: AM027 describes 8 physical 8 KB banks interleaved into 4 logical 512-bit-wide banks (16 KB regions); the
  mlir-aie target model reports `getNumBanks(...) = 4` for core tiles and 8 for memory tiles. [AM027,
  `AIETargetModel.h`]
- Program memory per tile: **16 KB**. [AM027] It can be written from outside (AXI blockwrites, control packets) only
  while the core is not fetching (it waits on a lock or is disabled); a concurrent access loses to the fetch and gets
  SLVERR [AM027]. Measured: control packets into a core that is running a loop never complete (the row's broadcast
  stalls).
- Core load / store: two 512-bit load units and one 512-bit store unit, each with an AGU (2D / 3D addressing). [AM027]
- Streams: one 32-bit input and one 32-bit output AXI4-Stream, plus 512-bit cascade streams (accumulator forwarding
  into the south or east neighbour) with a two-deep 512-bit FIFO on each side. [AM027] Measured: a core port carries a
  32-bit word per cycle, from a DMA or from another core's port (in one column, across columns, 6 columns away, in a
  3-way broadcast), and a cascade a 512-bit word per cycle in both directions (64-word loops ran at their bound: 3.5
  and 56 B/cycle). `get_ss()` compiles to `mov rX, ss` on the load A slot and `put_ms` to a store-slot `mov ms`, one
  word per instruction (there is no vector stream access). The stream switch moves 64-bit words, so an output port
  sends its words in pairs: a lone word waits in the port for the next one, or goes alone with TLAST (`put_ms(v, 1)`).
  A cascade read is `vmov.k dm, scd` on load A (4 per 2048-bit accumulator) and a write is `vmov mcd, bm` on the
  store slot, so it uses the same slots as an L1 C round trip (the ISA's `vaddmac.f dst, acc, scd, ...`, which adds
  the cascade inside the MAC, has no Peano intrinsic). Streams (core ports and DMA channels) and cascades are
  flow-controlled and exact during a dispatch, under any pacing, in every power mode. **A transfer still in flight
  between dispatches loses or duplicates data in every mode but `turbo` when its ends sit behind different clock
  gates: in two columns, or in a shim tile and its own column.** Clock gating stops the array's clock between
  dispatches (section 4), and an interface tile's column clock gate covers its column's memory tile and cores, not the
  interface tile itself [AM027 "Clocking Structure"]. Such a link repeats or drops 64-bit pairs (core-port, DMA and
  shim streams; DMA links also lost whole 1 KB BDs, and drains left DDR unwritten) or 512-bit cascade words (core
  links measured in all five modes, shim links in `default`, `performance` and `turbo`). Fills from DDR are such
  links, to the column's own cores too (shim -> core, shim -> memory tile -> core), and so are drains to DDR. A fill
  whose shim task's token was waited for still has its last words in the column: 2-5 of 12 such dispatch ends
  repeated some. Between the memory tile and cores of one column (core ports, DMA, N -> S cascades) a transfer pauses
  and resumes exactly. The same binaries fail in `performance` and are exact in `turbo`, at the same clock: the
  firmware's gating causes it, not the compilers. End a dispatch only after every transfer through a shim or between
  columns has arrived: after a sync on the drains of what its fills fed (`overlay.Sequence.sync(fills=True)`).
- DMA channels per tile: compute and shim tiles have 2 S2MM + 2 MM2S; memory tiles have 6 S2MM + 6 MM2S. [AM027,
  GEMM-gen]
- A core reads and writes its own data memory and the data memories of its north, south and west neighbours (shared
  data memory). [AM027, measured]
- Register files (the `aie2p` TableGen target model):
  - Scalar: `r0-r31` (32b), `m0-m7` (20b modifier), `p0-p7` (20b pointer).
    [llvm-aie `llvm/lib/Target/AIE/aie2p/AIE2PRegisterInfo.td`]
  - Vector: 24 x 256b `wl/wh`, aliasable as 12 x 512b `x` and 6 x 1024b `y`; 12 x 576b `ex` block-float registers
    overlap the `x` registers. [`AIE2PRegisterInfo.td`]
  - Mask: 4 x 128b `Q` registers for sparsity. [AM027]
  - Accumulators: 20 x 512b `bm`, aliased as 10 x 1024b `cm` and 5 x 2048b `dm`. Some summaries claim 12 / 6 / 3, and
    AM027's table is generic; ATB uses five 8x8 fp32 (2048b) accumulators for bfp16. Treat the compiler / assembly
    view as the ground truth. [`AIE2PRegisterInfo.td`, ATB, AM027]
- Vector unit: 32 x 32b multipliers, plus shuffle / shift / add / compare and SRS / UPS conversion [AM027]. AM027's
  wide fp8 and MX6 / MX9 multipliers belong to AIE-ML v2 "Telluride" (llvm-aie `aie2ps`), not to Strix (`aie2p`); the
  only wide block-float multiplier here is the bfp16ebs8 / ebs16 one. [measured: instruction set, mode fuzzing]

## 3. Memory tiles (L2)

- 512 KB per memory tile (`getMemTileSize = 0x00080000`), in 8 banks of 64 KB. [`AIETargetModel.h`, AM027]
- MemTile DMA channels 0-3 can access the east / west neighbours' banks and locks; channels 4-5 are local only.
  [AM027]
- MemTile BD ids are split by channel parity: even channels use BD 0-23, odd channels BD 24-47. [`AIETargetModel.h`]
- Locks: 16 per core / shim tile, 64 per memory tile. [`AIETargetModel.h`]

## 4. Clock and bandwidth

- NPU2 parts expose `h_clock` via `DRM_AMDXDNA_QUERY_CLOCK_METADATA`; the DPM levels' `.hclk` is the NPU clock (PMF
  `npuclk_freq`). The `h_clock` DPM levels in MHz are 792, 1056, 1152, 1267, 1267, 1408, 1584 and 1800; `turbo`
  selects the max (1800 MHz) and `powersaver` the min (792 MHz).
- Power modes for `xrt-smi configure --pmode <mode>`: `default` = dynamic DPM; `powersaver` = 792 MHz; `balanced` =
  medium DPM (1267 MHz); `performance` = 1800 MHz with clock gating on; `turbo` = 1800 MHz with clock gating off
  (cannot be set while an NPU context is active). `sudo xrt-smi configure --pmode performance --device
  0000:c5:00.1` is safe at any time. With clock gating on (every mode but `turbo`), the array's clock stops between
  dispatches: a core's timer advances the same ~0.1 M cycles per short dispatch whether the host waits 0 or 100 ms in
  between (182 M at 100 ms in `turbo`), every column by the same count; host register reads run it briefly. During a
  dispatch the cores count every cycle, stalls included, in every mode (a 1 M-cycle stall on a stream, a cascade or a
  lock counted 1.000-1.005 M in all five). What gating does to transfers still in flight: section 2.
- The cores' counters measure 1.81 GHz in turbo under any load; the reported `h_clock` is a lagging average.
- Off-chip bandwidth is set by the chip, not by the array. Measured with `artlite-probe` in power mode `default`, all at
  1.81 GHz, and also with all 32 cores running MMULs:

  | | Strix Halo (256-bit LPDDR5X-8000) | Krackan Point (128-bit LPDDR5X-7500) | Strix Point (DDR5-5600, Windows) |
  |---|---|---|---|
  | one shim MM2S channel / one shim's two | 13.9 / 26.9 GB/s | 14.2 / 28.1 GB/s | 11.5 / 21.4 GB/s |
  | all 16 channels: read / write / 8 read + 8 write | 56.8 / 57.6 / 76.1 | 97.8 / 87.2 / 88.2 | 53.2 / 39.9 / 53.4 |
  | read per array cycle | 31.4 B: one 32 B port at the array clock | 54.1 B: 81% of its 120 GB/s bus | 29.4 B: 59% of its 90 GB/s |

  On every chip, a DMA channel and a stream-switch port carry 8 B/cycle (14.4 GB/s) and a shim's 128-bit AXI master
  carries 16 B/cycle; what all 8 shims reach together is set by the SoC. AMD's Strix Point slide gives "NPU Datapath -
  32B/cycle" (Hot Chips 2024 Zen 5 talk, p. 20) without a clock, direction or port count; Krackan's NPU reads more than
  32 B/cycle at any fabric clock. Papers report ~65 GB/s effective on Strix Point [ATB] and ~50 GB/s in GEMM-shaped
  transfers on a DDR5-5600 Krackan [GEMM-gen]. The full table is in aie-kernel-perf-optimization
  `reference/data-movement.md`.

## 5. Vector widths and data types

- The optimal vector width is **512 bits** (`v32` for bf16 / int16, `v64` for int8, `v16` for float / int32), i.e.
  `optimal_elements = 512 / element_bits`. 256-bit loads / stores (`v16` bf16) lower to half-register `vldb wl` and
  leave half of the 512-bit port unused. [measured: v16 vs. v32 assembly of the same kernels]
- The `tanh` / `exp2` intrinsics consume 16-element float vectors (512b of float): for bf16, split into 16-element
  halves, compute, then `concat`. AIE2P has hardware `vtanh` and `vexp2`, both approximate (their errors and the
  LUT-based replacements are covered in `operators/kmath/` (`km.act`, `km.table_pass`) and aie-kernel-perf-optimization
  `reference/numerics.md`).
- The lane permutations (`vshuffle`'s 56 modes, shifts, broadcasts, selects; aie_api's permutations by cost and their
  shorter forms in `shuffles.h`) as measured on the NPU: `reference/vshuffle-modes.md`.
- BFP16 (`bfp16ebs8`): 8 mantissas share one 8-bit exponent, 9 bytes per 8 elements. [ATB]
- Block vector types of the NPU2 target model: `v8bfp16ebs8` and `v16bfp16ebs16`.
  [mlir-aie `lib/Dialect/AIE/IR/AIETargetModel.cpp`]

## 6. Matrix multiplication / MMUL

- There is no native bf16 mmul: `aie::mmul<*,8,8,bfloat16>` lowers to elementwise-emulated intrinsics (II 34 for a
  4-MAC k-step loop). The hardware 8x8x8 path is bfp16ebs8 (`mac_8x8_8x8T`), as used by the GEMMs (`gemm/mac.py`).
  [measured, `artlite.measure_ii`, ATB]
- IRON's bf16 `kernels.mm(...)` uses the `(4, 8, 8)` mmul geometry on AIE2P; with
  `emulate_bf16_mmul_with_bfp16=True` it switches to `(8, 8, 8)`. [mlir-aie `python/iron/kernels/linalg.py`]
- Use `kernels.mm(...).mac_dims` instead of hardcoding the tiling: the returned `ExternalFunction` knows the layout the
  compiled kernel expects. [mlir-aie `programming_guide/iron_configuration.md`]
- An operand assembled for an `mmul` must be written in the exact layout the `mmul` expects; otherwise the consumer
  falls back to scalar byte copies. [mlir-aie `skills/aie-kernel-opt`]
- GEMM tiling has four levels: the AIE API intrinsic tile `r x s x t` (8x8x8 for `bfp16ebs8`), the L1 kernel tile
  `m_ct x k_ct x n_ct`, the whole-array native tile, and the outer `M x K x N`. The L1 dimensions are integer
  multiples of `r, s, t`. [GEMM-gen, mlir-aie `programming_examples/ml/block_datatypes/gemm_asymmetric_tile_buffering`]

## 7. L1 capacity and tiling

- L1 overflow (ObjectFifo buffers + BSS + stack over ~64 KB) is undefined behaviour (there is no stack protector):
  split the work across tiles or cascade partial results. [mlir-aie `skills/aie-hw-bringup`]
- The GEMM papers' tiling results (L1 capacity, asymmetric buffering, the NPU2 mapping): `reference/papers.md`.

## 8. DMA, ObjectFifo and BD limits

Read `reference/dma.md` before writing a new walk, link or BD: what builds, what hangs, and the transfers the array
chooses itself. The hard limits:

| limit | value |
|---|---|
| walk and transfer granularity | 4 bytes (i32) |
| BDs per tile: core / shim / memory tile | 16 / 16 / 48 (24 per channel parity) |
| BD dimensions | core / shim 3, memory tile 4; a core BD's sizes at most 255 |
| length fields: core / memory tile / shim | 14 / 17 / 32 bits |
| wrap fields: core / memory tile and shim | 8 / 10 bits |
| shim innermost dimension | at most 1023 words |
| memory-tile channels | 6 S2MM + 6 MM2S |
| task queue per channel | 4 tasks |
| `split` / `join` offsets | in elements, not bytes |
| a transfer shorter than its BD | only with finish-on-TLAST, else the dispatch hangs |
| AxQoS | 0 (1 and 15 hang the NPU) |

## 9. Peano and aie_api traps

Crashes:
- **`MachineBlockPlacement` "Not a current successor!"**: caused by a flag test inside certain loops (`if (flags & F)`
  in a loop body). Choose between two functions outside the loop, or always do the work.
- **PreLegalizerCombiner segfault**: caused by a rolled loop around bfp16 operands whose exponent or mask depends on the
  iteration (`e8(h ? a : b)`, `broadcast(h ? 12 : 3)`); unroll that loop.
- **`AIE_LOOP_UNROLL` in an always_inline helper inlined into a loop** makes llvm-aie emit a debug location in the
  wrong subprogram. This shows up as "Broken module found" (`!dbg attachment points at wrong subprogram`) only with
  line tables, so measure_ii's compile fails while the plain build works. Write the unrolled body out by hand.
- Peano cannot lower inline `asm` or `__builtin_return_address` ("cannot select ... llvm.returnaddress").

Code generation:
- **Constants live from a function's entry**: Peano's GlobalISel runs no Localizer pass, so every constant a function
  uses is materialized in its entry block. One used after a call stays live across the call and is spilled (an fp32
  vector constant that feeds an add goes in accumulator form: 4 stores and 4 loads per 16 lanes); a call-free function
  with many constants spills them too. `al::late<N>(c)` (`kernel_lib.h`) builds a broadcast where it is used, from a
  volatile scalar: kmath's out-of-line softplus 1248 -> 960 B (frame 2560 -> 576 B), sigmoid_32 frame 1216 -> 448 B.
  Use it in out-of-line functions only (in a loop it is rebuilt every iteration), and only where it measures smaller:
  expm1, whose polynomial runs before its call, grew by 16-32 B.

Silent wrong results:
- **A load followed by a store to the same address can be reordered** (`yv = load(y); store(y, zeros); ... use(yv)`:
  the store issued one cycle after the load, and the load saw it). Store after the last use.
- **A rolled `extract<8>(h)` loop stored the wrong lanes** (in addition to compiling to a switch): unroll lane loops.
- **`aie::shuffle_up / down*` of a 2048-bit vector** returns an uninitialized vector, with no diagnostic, unless the
  shift is the native length known at compile time (`shuffle_down`: for every shift). This is aie_api #18, fixed by its
  PR #19 but not yet in mlir-aie: shift 1024-bit halves instead.
  At any width, the lowest n lanes of `aie::shuffle_up(v, n)` are not zeros (they come from the shift's other
  register): use `shuffle_up_fill` with a zero vector, or `shuffle_up_rotate` (Q8_0H's centering panels,
  `formats/q4.mm.cc.jinja`).
- **A vector access of 64 B or more (`load_v<32>` of bf16, `aie::store_v` of 64 fp32) at an address that is 32-B but
  not 64-B aligned** goes 32 B lower (the low address bits are dropped), so its stores overwrite the 32 B before the
  buffer (in sd15, the d-80 attention scores placed 1440 B into the Q object clobbered the queries' last rows). Start
  such buffers at 64-B boundaries, or access a 32-B-aligned window as two 32-B halves (`decode/design.moe.cc.jinja`'s MoE
  accumulator).
- **A bfp16 block-vector stream (`al::BIn`) constructed at an address that is not 64-B aligned** (a 72-B panel inside
  a packed array) reads garbage (NaN state or wrong values, as with the qwen35 decode's second pair of P panels at
  3 x 288 B), and so does a `seek` to such a position (a rewind by a panel count that is not a multiple of 8, e.g. 5
  panels = 360 B). Open one stream at the array's start and pop in order, or pad each array of panels to 64 B.
- **Sub-byte and block-float pointer arithmetic**: loop-carried or large-offset `uint4*` advancement can return zeros
  or garbage, and `sizeof(bfp16ebs8)` is 9 while `sizeof(uint4)` is 1. Address panels as `al::panel` (72 bytes,
  `p + n`; the panel streams take them) and nibbles as the bytes of a `uint8_t` array, converted to `uint4 *` only at
  the load. `aie::load_v<N>(uint4*)` + `.unpack()` yields linear nibble
  order (lane `2i` = low nibble of byte `i`); a 1024-bit `load_v<256>(uint4*)` + unpack + `to_float<bfloat16>` is
  bit-exact.
- `alignas()` does not work for `bfloat16` on AIE: use `__attribute__((aligned(64)))` (see NPU pitfalls in
  `docs/development.md`: 64-byte alignment of 128-byte loads).
- `AIE_LOOP_IGNORE_MEM_DEPS` also drops the compiler's spill / reload ordering, so a spilling loop computes garbage.
- **`acquire_greater_equal(lock, n)` with n = 0 is `acquire_equal(lock, 0)`** (it passes `-n`, and -0 is the
  acquire-equal encoding): the core waits until the lock is empty, which a counting lock whose DMA keeps filling never
  is (a hang). Where a count can be 0, use the conditional forms `acquire_greater_equal(lock, n, cond)` /
  `release(lock, n, cond)` (the DiT's `_ktn`).
- **An indirect tail call whose target lands in p6 or p7** (a call through a function pointer in tail position whose
  pointer arguments fill p0 .. p5, or keep p5 busy) jumps to the caller's saved pointer: the epilogue restores the
  callee-saved p6 / p7 from the stack over the target before `j p6` reads it (llvm-aie issue #1607, PR #1608, not in
  the pinned wheel). The core runs whatever that pointer addresses (a stale code page) and its stack pointer drifts by
  the frame. Every build refuses the code pattern (`checks.restored_jumps`: `j pN` after `lda pN, [sp, ...]`). Make
  the call a call, not a tail call: read an argument after it through a volatile pointer
  (`decode/design.helper.cc.jinja`).
- **A lock acquire before a call can land in the call's delay slots** (`jl p0` with `acq` in slot 4): the core then
  fetches the callee before the acquire completes. This is fatal when the wait is for that very code (pages written by
  control packets): the core runs stale code, and its fetch then blocks the writes. Put
  `__builtin_aie2p_sched_barrier()` after the acquire, and make the call through a resident noinline function
  (`paging.check_pager` checks a pager's ELF).
- **Jinja `trim_blocks`** eats the newline after a block tag, so `{% endif %}` at the end of a line glues the next line
  onto it (e.g. `inline` onto a return type). Put block tags on separate lines, and read the rendered `kernel.cc` in
  the cache dir.

Address spaces and layout:
- Bank annotations are address spaces `a=5`, `b=6`, `c=7`, `d=8` (`__aie_dm_resource_a` etc.); aie_api's
  `fifo_buffer_stream` propagates them.
- **Function placement in `.text` follows Clang's order of first reference**, not the source order: an extern
  function called from an earlier one is emitted after its caller, and templates and internal-linkage helpers are
  deferred to the end of the translation unit. Code that must sit at the same address in two builds (patched variants)
  needs plain external functions and a table that references them in the wanted order. A call into an empty function of
  the same translation unit is deleted (it is inferred to be side-effect free); weak definitions block that inference
  (and inlining).
- The firmware's PDI-load reset between configurations leaves program and data memory unchanged (AM027's zeroing
  "upon boot and reset" does not apply here; measured: a word written before the reset reads back after it), so a
  buffer that must start at 0 needs an `initial_value`.

## 10. Stack

- Stack size is set per `Worker` (`stack_size=<bytes>`) and becomes the linker-script allocation for that core
  (`_sp_start_value_DM_stack` + `. += <size>`). Measure a kernel's per-function usage with `ARTLITE_MEASURE_II=1`
  (`stack N B` per function), with `-fstack-size-section` + `llvm-readelf <o> --stack-sizes`, or from the
  `paddxm [sp], #<offset>` prolog in the assembly. The static maximum is a lower bound. Every compile's `checks.py`
  compares the deepest call chain plus the frame of aiecc's core function (64-128 B) with `stack_size` (a kernel that
  needed exactly `stack_size` still zeroed parts of a workspace); a decode GEMV dispatcher's code pages count as its
  callees.
- A frame is mostly spills: a loop that holds 64-lane values (bfp16 panels, 64-lane accumulators) across iterations
  spills them (Q4_K's 8-slot offsets, holding four sum panels over a loop of row groups, take 1.6 KB; one loop over
  (row group, super-block) that pops each one's panels takes 256 B). Where L1 is tight, size the stack to the deepest
  chain (`decode.design.STACK8`).
- **Stack overflow is silent and has a parity signature.** A spill area past the reservation clobbers the adjacent
  ObjectFifo buffer, so the corruption hits alternating k-tiles / buffer parities ("even k-tile, first panels wrong +
  NaN") and looks like a DMA / layout bug. Unrolling or straight-lining pipelined code can triple stack usage:
  re-measure after restructuring.

## 11. Quantization formats

- Each tile format has a slot in `src/artlite/formats/` (its geometry, lossless packing and kernel fragments;
  `docs/code-map.md`). The decode GEMV kernels and the prefill GEMM (`gemm/gemm_q.py`) document their dequant
  arithmetic (unsigned codes zipped with 0x43 into bf16 `128 + q`, offsets folded into the accumulator). bfp16ebs8 host
  helpers live in `src/artlite/operators/bfp16.py`.

## 12. A design to copy

- **The GEMM MAC loop** (`src/artlite/gemm/mac.py`, GemmQ / GemmQd): `aie::mmul<8,8,8,bfp16ebs8>` over aie_api
  block-vector streams with explicit bank annotations (`__aie_dm_resource_*`), as one flat II 32 loop per stripe
  (persistent streams rewound by 2-D seeks, separate `__restrict` C load / store pointers).

## 13. Numerical verification

- Compare with absolute and relative tolerances (`tests/numerics.py` `verify_close`; ATB's GEMM uses `abs_tol=0.5`,
  `rel_tol=0.10` for 2x bf16), with the reference rounded to bf16 first; use `torch.equal` where the arithmetic order
  matches the kernel's. [ATB]
- For large outputs, a stochastic 1000-sample check is acceptable.
- One-hot A / B inputs catch layout regressions.

## 14. Build checklist

Debugging a hang or wrong output on the NPU: the npu-debugging skill.

- The compile cache key (`docs/development.md`, Operators) covers the rendered sources, flags, design MLIR,
  `operators.h` and the toolchain versions; in-place edits of installed toolchain headers are not detected, so set
  `ARTLITE_IGNORE_CACHE=1`.
- `ARTLITE_LOG_COMMANDS=1` with `ARTLITE_IGNORE_CACHE=1` shows the exact `clang++` / `aiecc` invocations.
- Bring designs up incrementally: one block / layer at a time, then the host handoff between dispatches, then the
  whole chain. [mlir-aie `skills/aie-hw-bringup`]
- Before blaming the compiler, rule out the stack (section 10), the layout (`tests/dma_model.py`) and the DMA
  patterns. When a stored value reads back as the buffer's initial value, check the store's address in the `.s` file.
- Program memory overflow (`_XAie_LoadProgMemSection: Overflow of program memory`, or "section '.text' will not fit
  in region 'program'"): see aie-kernel-perf-optimization section 5.

## 15. Performance reference points

- BFP16 8x8x8 MAC: 512 MACs per cycle per core, which at ~1.8 GHz is 1.84 TFLOPS per core and 58.8 TFLOPS peak for 32
  cores. [ATB]
- An Artlite library's design switch costs ~80-90 µs (aie-kernel-perf-optimization `reference/data-movement.md`).
- The papers' GEMM throughputs, tile sizes and reconfiguration cost: `reference/papers.md`.

## 16. Sources of truth

- AM027 (AIE-ML v2 architecture: tiles, memory, registers, vector unit, DMA) and AM029 (AIE-ML v2 register
  reference); UG1079 (AI Engine kernel / graph programming, AIE1-oriented, but the concepts transfer).
- mlir-aie `include/aie/Dialect/AIE/IR/AIETargetModel.h` (rows, columns, BD / lock / bank counts) and
  `lib/Dialect/AIE/IR/AIETargetModel.cpp` (block formats, DMA details).
- llvm-aie `llvm/lib/Target/AIE/aie2p/AIE2PRegisterInfo.td` (the register file).
- mlir-aie `skills/aie-kernel-opt` (kernel optimization catalog) and `skills/aie-hw-bringup` (bring-up and
  bisection).

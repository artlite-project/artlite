---
name: aie2p-coding
description: AIE2P (NPU2 / XDNA2) facts and constraints for writing Artlite kernels and array designs - tile, memtile and register-file architecture, clocks and bandwidth, vector widths and MMUL shapes, L1 budget and GEMM tiling, DMA / BD / ObjectFifo limits (what builds, what hangs), Peano and aie_api traps (crashes, miscompiles, silent garbage), stack sizing, numerical verification, the build checklist and performance reference points. Use when writing or debugging a new kernel or design, choosing tile sizes or data layouts, checking a hardware limit, or when a compile crashes or a kernel returns wrong values. Use aie-kernel-loops to write a kernel's loops, npu-overlay for host-built transactions, npu-debugging for a hang or wrong output on the NPU, and aie-kernel-perf-optimization to make an operator fast.
---

# AIE2P coding reference

What the AIE2P array is and what breaks on it. Each point names its source: AMD manuals by number (AM027: AIE-ML v2
architecture, AM029: its register reference), mlir-aie / llvm-aie paths relative to their checkouts
(`docs/development.md` "References"), papers by title, or "measured" (on this machine).

Related skills: **aie-kernel-loops** (the source rules every kernel loop follows: widths, compile-time shapes and
lanes, `__restrict` parameters, bank qualifiers, and no division, branches or calls in loop bodies; its
`reference/compiler-feedback.md` covers reading schedules, spills and assembly), **npu-overlay** (host-built
transactions: push order, fences, BD reuse, the checks before a new op), **npu-debugging** (a hang or wrong output on
the NPU), **aie-kernel-perf-optimization** (speed),
**measure-ii** (loop schedules), **profiling** (counters).

The two GEMM papers cited: [ATB] "Can Asymmetric Tile Buffering Be Beneficial?" (BFP16 GEMM on XDNA2: microkernel and
tiling model) and [GEMM-gen] "Striking the Balance: GEMM Performance Optimization Across Generations of Ryzen AI
NPUs" (GEMM design and evaluation on XDNA / XDNA2).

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
  columns has arrived: after a sync on the drains of what its fills fed (`overlay.Sequence.cut`).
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

- In a GEMM, each output tile is fully accumulated in L1 before write-back, because memory tiles have no accumulators.
  [ATB]
- Arithmetic intensity favours a small `T_K` and a large asymmetry ratio `rho`; compute efficiency favours a large
  `T_K` and a small `rho`. [ATB]
- Asymmetric tile buffering: keep the buffered `M` dimension of A (`T_MA`) smaller than the C tile (`T_MC`), with
  `rho = T_MC / T_MA`. ATB's whole-array L1 constraint is `2a/rho*T_MC*T_K + 2b*T_K*T_N + c*T_MC*T_N <= 63 KB`. [ATB]
- Whole-array tiling for NPU2 (4 rows, 8 columns): `T^L2_M = 4*T^L1_MC`, `T^L2_N = 8*T^L1_N`, `T^L2_K = T^L1_K`.
  [ATB]
- GEMM mapping is output-stationary: the C tile stays in L1 for the whole K reduction while A and B stream in. A single
  L1 C buffer with double-buffered A / B frees L1 for a larger `m_ct x k_ct x n_ct`, which is up to ~18% faster on XDNA2
  than a double-buffered C. [GEMM-gen]
- On XDNA2, store B column-major when possible: A and B then both traverse `k_mt` contiguous bytes, which gives ~19%
  higher int8-int8 throughput, ~25% higher int8-int16 and ~8.7% higher bf16-bf16 than row-major B, with less
  variability. [GEMM-gen]
- L1 overflow (ObjectFifo buffers + BSS + stack over ~64 KB) is undefined behaviour (there is no stack protector):
  split the work across tiles or cascade partial results. [mlir-aie `skills/aie-hw-bringup`]

## 8. DMA, ObjectFifo and BD limits

Walks:
- AIE2P DMA transformations (ObjectFifo `to_stream` / `from_stream`) work at **4-byte (i32)** granularity, with no
  sub-word unpacking, zero-stride replication or transposes. Pure data movement (transposes, deinterleaves, gathers)
  fits in ObjectFifo forwards when the element is >= 4 bytes; smaller types need DMA plus a kernel (`VSHUFFLE`).
  [GEMM-gen, mlir-aie `skills/aie-kernel-opt`]
- ObjectFifo walks are `TensorAccessPattern`s over one transfer (offset 0; `operators.design.stream_walk` builds one
  from (size, stride) pairs), with dimensions listed **outermost first**: sizes `[8, 3]` and strides `[1, 8]` mean
  `for i in range(8): for j in range(3): idx = i*1 + j*8`.
  [mlir-aie `programming_guide/section-2/section-2c/to_stream_transformations`]
- An explicit 1-dim `to_stream` (sizes `[N]`, strides `[1]`) on an ObjectFifo forward is NOT the same as `None`: it
  bakes in per-object strides that desynchronize the stream (objects get replayed). Use `to_stream=None` for a linear
  split.
- IRON zeroes the stride of an outer tap dimension of size 1, so a parameterized length over a `[1, 1, d1, d0]` tap
  re-reads its first pass. Give that dimension size 2 and set the unit explicitly (`ChainPart(length_unit=d1 d0)`).
- A small-shape bring-up (`K == mtk`, one strip per fill) can be correct while the multi-window path (`K > mtk`)
  misdelivers. Verify layout changes at a shape with window refills, on the host first (`tests/dma_model.py`,
  `tests/gemm/test_dma.py`).
- Host-built BDs and task queues (overlays): memtile walks that hang the DMA and kill the firmware, pushes onto a full
  queue, tokens versus status polls, BD reuse: the **npu-overlay** skill.

Links and FIFOs:
- `cons().split` and `prod().join` offsets are in **elements**, not bytes.
- `split` cannot de-interleave: the link lowering cuts the memtile pool into consecutive segments. Deliver
  `[K rows | V rows]` from the shim and split at the boundary. A `split` link writes its input segment by segment: the
  input FIFO's `from_stream` walks one segment (`offsets[i + 1] - offsets[i]` elements), and each output's `to_stream`
  walks that output's segment.
- A join's segments must match what each input sends per joined object. A mismatch (for example, a core object grown to
  two query blocks while the join's offsets still describe one) does not fail at build time; the dispatch hangs
  (TIMEOUT, state 8). An input may send its segment as smaller objects (a core's 288-byte chunks fill a 46 KB segment),
  and a one-input join's `from_stream` may interleave them (the `prefill.norm` hold design writes two groups' half
  panels into whole panel rows).
- A join streams each core's segment whole: the core's BD length is its object size, and the joined FIFO's
  `to_stream` applies per segment. To send part of a larger core buffer, make the object that part and pin the rest
  right after it (`pin_l1_buffers`; prefill attention's `qx`).
- A memtile has 6 S2MM and 6 MM2S channels, so a design that joins a seventh stream into one memtile does not build.
- A release must match an acquire in the same loop body (aiecc), so two regions that a core must hold at the same time
  cannot stream separately; interleave them into one stream of pairs.
- Pool sizes: a pool is sized from the acquires (largest + 1), so `acquire(2)` deepens a depth-2 pool by one (also with
  `cons(depth=2)`), while `forward(depth=3)` with `acquire(1)` still gives 2 objects. IRON honors each endpoint's
  depth only when it emits per-endpoint depths, i.e. when the endpoints' depths differ (if they are all equal, it emits
  a single number sized from the acquires). So a core that holds both objects of a depth-2 consumer gets 2 buffers when
  the producer's depth is set to a different value (the qwen35 decode's A forward uses `depth=3` with consumers at 2
  and 2: `decode.design.A_FWD`). Acquires are cumulative (`acquire(1)` twice still holds one object): to hold two, use
  a single `acquire(2)`.
- A FIFO between vertical neighbours lowers to shared memory: a pool in the producer's memory plus locks, with no DMA
  and no BDs (aie-kernel-perf-optimization `reference/restructurings.md` R12).
- FIFO depth: depth 2 on weights enables pipelining; depth > 1 on B / C can blow up program memory through unrolled
  worker bodies.
- IRON `Runtime(seq, [...])` takes the FIFO endpoints of a sequence argument as a list (one per column or row), not
  as a dict.
- Runtime `TaskGroup`s express cross-phase dependencies. A single `TaskGroup` defers all awaits to the end and can
  race.

BDs:
- Counts: core / shim tiles have 16 BDs, memory tiles 48 (24 per channel parity). Core / shim BDs address 3-D; memory
  tile BDs address 4-D, with compression and constant padding. [`AIETargetModel.h`, AM027]
- Fields: core `Buffer_Length` is 14 bits, memory tile 17 bits (one memtile BD moves < 512 KB, which is enough for a
  442 KB A strip resent per pass), shim 32 bits; wrap counts are 8 bits (core) and 10 bits (memory tile / shim). A C
  FIFO of `memref<64128xf32>` fails with `Size may not exceed 1023`: tile or stream large outputs. A BD chain cannot
  carry a repeat count. [`AIETargetModel.h`]
- Memtile BD ids run out with deep FIFOs of a BD per object: an A FIFO of depth 8-12 next to an X FIFO of depth 8
  failed (6 and 4 work), and depth 16 failed elsewhere. A link's two directions on the same channel number draw from
  the same parity; pinning the channels (`cons(port=Port.dma(n))` for the memtile S2MM, `forward(port=)` for its MM2S)
  puts them on different parities (depth 20-22 then compiles). A contiguous memtile pool (`aie.objectfifo.pool`'s
  `contiguous`, set on the resolved module by `l1_layout.walk_pools`) is one buffer that one iterating BD per end walks:
  any depth up to the locks' largest value (63) in two BDs. The pinned MLIR-AIE makes a pool contiguous by itself only
  where the tile's BDs fall short, without counting BDs the host writes (page stores): set it.
- Shim BDs have 3 dims plus the outer repeat, and the innermost dimension holds at most 1023 words
  (`docs/development.md`, NPU pitfalls), so write long rows as `[n][512 words]`. An inner run of 1280 words fails
  lowering ("Do not include the highest dimension size in transfer length"); a longer one can instead make aiecc run
  for 25+ minutes. A gathered unit longer than 1023 words (32-row slices of 128 B per row = 1024 words) is sent as
  sub-units of 16 rows; the memtile then receives `[sub-unit][tile][row 16]`, and the consumer reads its rows in that
  order (`GemmQOperator.us`, the Q4 slot's dequant row permutation).
- A BD ends with TLAST, so a stream of control packets split over BDs (a page's slots) must hold whole packets in each
  BD; a packet that crosses the end is cut and the rest is misparsed (`paging.Pager.slots`).
- A core's DMA can stream into the core's own TileControl (a packet flow inside its switchbox: `paging.loop_flow`; one
  packet id on all 32 cores routes, because the flows never meet). `get_coreid()` returns `col << 16 | row`.
- A core-tile BD takes either no lock or exactly one acquire and one release (aiecc). For a buffer filled by two BDs in
  turn (an object split over two L1 regions, as in the vision overlay's `design.R23`), the first BD acquires the free
  lock and releases a lock that only the DMA uses, and the second acquires that lock and releases the full lock.
- Core BD sizes are at most 255 per dimension, and IRON coalesces contiguous tap dimensions first (a `[2, 9, 128]` walk
  of 1152-word runs becomes `[2, 1152]`, which fails with "Size may not exceed 255"). A long contiguous run becomes a
  length-only BD (rank 1, stride 1), so split the buffer into one BD per run instead.
- A memtile walk that reads past the 512 KB memtile hangs the dispatch (TDR, no error), for example a tensor at the
  top of the heap whose consumer reads whole fixed-size objects past its end (sd15's GEMM residual reads; `Gemm` asserts
  against it).
- A chained fill with more BDs uses up shim BD ids: keep each column's chains within 14 BDs (`b_chain` asserts it).
- Shim BD iteration (word 6): `Iteration_Current` is bits 31:26, `Iteration_Wrap` bits 25:20 (= count - 1),
  `Iteration_Stepsize` bits 19:0 (= words - 1). A repeated task advances its base address on each execution, so one BD
  writes nh x nph consecutive objects (`txn.shim_bd(..., iteration=(step_words, count))`).
- A memtile BD's word 6 changes under the DMA: `Iteration_Current` (bits 28:23) advances each time the BD loads
  (AM029 DMA_BD0_6); writing the BD resets it, so a BD reused unwritten starts where it stopped (npu-overlay).
- A memory tile's DMA can be driven from the runtime sequence (`prefill.attn.ring.ring_memtiles`: in the split module,
  a forward's memtile pool and endpoints are replaced by the `aie.route_endpoint`s that the routes name, plus buffers,
  locks and `dma_configure_task_for` tasks that start once per dispatch and are freed after the drains). A runtime BD
  has three data dimensions plus its iteration (`#aie.bd_iteration`, the outermost slot), so the memtile's fourth
  dimension is out of reach, and a BD with locks takes exactly one acquire and one release (a lock between two BDs
  passes the turn). A walk that needs four dimensions moves to the other side: the S2MM writes each object with the
  inverse walk (one BD per object), and the MM2S reads linearly. IRON checks that a FIFO's runtime transfers are whole
  objects.
- Runtime-variable lengths (a KV fill up to the current position): in compiled designs, use a scratchpad
  `length_parameter` (`fill(tap, length_parameter=)` for n passes of `tap`; `ChainPart(length_parameter=)`), which the
  firmware applies at dispatch at no measurable cost, in whole steps of the walk's third dimension. In host
  transactions, the BD is built with the length. The core derives the same trip count from the data it receives.
- Scratchpad offset parameters are range-checked against the argument's declared size (a value that would move a
  transfer past its buffer raises at write time), so declare the argument with the padding the largest offset needs
  (the overlays' `KV_PAD`). In a library ELF a parameter has a single range, the tightest among the designs that read
  it: the largest chunk's transfer from the offset also bounds the smallest chunk's offset, so pad by the largest
  chunk.
- With only 16 shim BDs, large GEMM K / output dimensions reuse BDs in flight, synchronized by task-completion tokens
  of the command processor's per-channel task queues (at most 4 queued tasks per channel). [GEMM-gen, AM027]
- A GEMM's DDR -> NPU transfers need a long enough contiguous `k_mt` (and a matching `k_ct`) to reach effective DRAM
  bandwidth: choose the smallest `k_mt` at the saturation point, since larger ones inflate L2 padding. The A tile's
  L2 -> L1 transform splits the 5-D iteration into a 4-D MemTile transform and a 3-D CompTile S2MM transform,
  linearizing the inner `r x s` tile into one dimension. [GEMM-gen]

Transfers the array chooses (control packets into a shim) [measured]:
- Packets that a shim's own MM2S channel streams reach its TileControl and can write its BDs, locks and task queues;
  packets from the array do not reach a shim's TileControl. So a core writes the packets (constant words from the
  host, plus addresses it computes) into its output stream, and they come back from DDR on the shim's MM2S. Route: the
  channel's slave port (MM2S0 = South 3, MM2S1 = South 7) in packet mode, a slot for the packets' id on an arbiter and
  an msel that no flow uses, and master Tile_Ctrl (0x3F000) in packet mode enabling that msel, with the header kept.
  aiecc numbers the packet flows through a shim's switch upward from arbiter 0 and msel 0 (5 arbiters where several
  flows pass). A stream on the control route's arbiter and msel feeds its words to TileControl as control packets,
  whereas one on the same arbiter with another msel does not (`moe.route.check_route` reads the configuration and
  refuses the first case). A packet-switched ObjectFifo (`transport=Transport.dma(Packet(id))`) shares the channel at
  no measurable cost. Its fills' BDs carry Enable_Packet and the packet id (word 2, bits 30 and 23:19, above the
  address's high bits); a host patch of a BD's address must keep them, or the first data word routes as a header and
  causes a TDR. IRON's placer counts a PacketFlow's DMA source as a channel next to an ObjectFifo's on the same channel
  ("requires ... DMA channels"), so the host writes that route itself (slot and master: two words).
- Order the DDR round trip with a shim lock (0x14000 + 16 n), not a firmware sync: the drain's S2MM BD releases it and
  the packets' MM2S BD acquires it (word 7), and both are pushed at once. From a core's release of the packets until
  the first 9 KB object of the BD they pushed arrives in its L1 takes ~2.6 us on 8 columns (~7.6 us with a TCT sync
  between drain and read).
- The packets may write whole BDs (two 4-word packets each, with no host template) and push them, chained behind one
  push. Validate them on the host: a BD id past 15 writes the channels' control and queue registers, and AxQoS 1 or 15
  hangs the NPU (8 does nothing: keep 0).
- Device and host pushes share a queue of 4, and the firmware's TCT waits count device-pushed tokens. Host pushes after
  a device push keep their order only once the transaction has observed that push (the packets' last write sets a shim
  lock that the transaction maskpolls); without that, they overtake it.
- Self-chaining gather on one channel: [block k: rewrite chain k's row addresses, push chain k, write and push block
  k + 1's BD] [chain k] [block k + 1] ... FIFO order keeps each block off BDs that are still in use, with the queue at
  <= 3. Per channel this costs ~1 us per block + ~0.15 us per row BD; 8 columns come within 2-5% of contiguous reads.
- **Finish on TLAST** (an S2MM channel's FoT_Mode, bits 17:16 of its DMA_S2MM_<ch>_Ctrl, 1 = no counts; memtile
  0xA0600 + 8 ch; mlir-aie has no API for it, so use a maskwrite in the runtime sequence, with the FIFO's channel pinned
  by `cons(port=Port.dma(n))`): a BD ends at the stream's TLAST (every shim BD sends one at its end), so a sender may
  send less than the object. A split's input BDs (one per part, each with its walk) each end on their part's TLAST. An
  expert GEMM's A strips use this: a strip without valid rows is sent as one 72-byte marker panel, which its core
  checks (`moe.expert_gemm`).
  Without FoT, such a short transfer hangs the dispatch. A runtime-sequence transfer that is not made of whole objects
  fails mlir-aie's verifier, so send such transfers from control packets (or, in a standalone operator, with a raw
  `npu_writebd`; a library's assembler maps every data BD to an argument slot).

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

- The GGUF-derived tile formats (Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q2_K, Q3_K, BF16, BFP16) each have a slot in
  `src/artlite/formats/` that holds their geometry, lossless packing, reference numerics and kernel fragments. The
  decode GEMV kernels and the prefill GEMM (`gemm/gemm_q.py`) document their dequant arithmetic (unsigned codes zipped
  with 0x43 into bf16 `128 + q`, offsets folded into the accumulator). bfp16ebs8 host helpers live in
  `src/artlite/operators/bfp16.py`.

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
- Whole-array BFP16-BF16 mixed GEMM on Strix Point: up to 24.6 TFLOPS with the `128x64x128` asymmetric tile. [ATB]
- Single-core balanced kernels on XDNA2: bf16-bf16 `112x48x96` (137.2 MACs per cycle, 60 KB L1, 61% L2), int8-int8
  `144x72x144` (343 MACs per cycle). XDNA2 `k_mt`: int8-int8 432, int8-int32 384, bf16-bf16 384. [GEMM-gen]
- Whole-array GEMM peak TOPS on XDNA2 (column-major B): int8-int8 38.05, int8-int16 31.52, int8-int32 25.31,
  bf16-bf16 14.71. [GEMM-gen]
- A full xclbin reconfiguration costs ~4.9 ms on XDNA2, about as much as a 4K GEMM; overlapping reconfiguration with
  DMA gains ~28% on int8-int16 in GEMM-gen's design. [GEMM-gen] (An Artlite library's design switch costs ~80-90 µs:
  `data-movement.md`.)

## 16. Sources of truth

- AM027 (AIE-ML v2 architecture: tiles, memory, registers, vector unit, DMA) and AM029 (AIE-ML v2 register
  reference); UG1079 (AI Engine kernel / graph programming, AIE1-oriented, but the concepts transfer).
- mlir-aie `include/aie/Dialect/AIE/IR/AIETargetModel.h` (rows, columns, BD / lock / bank counts) and
  `lib/Dialect/AIE/IR/AIETargetModel.cpp` (block formats, DMA details).
- llvm-aie `llvm/lib/Target/AIE/aie2p/AIE2PRegisterInfo.td` (the register file).
- mlir-aie `skills/aie-kernel-opt` (kernel optimization catalog) and `skills/aie-hw-bringup` (bring-up and
  bisection).

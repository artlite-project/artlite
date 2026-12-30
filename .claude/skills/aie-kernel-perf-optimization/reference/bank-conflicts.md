# DM banks and bank conflicts

How accesses to a core's data memory collide, how to find the collisions on the NPU, and how buffer placement removes
them. `SKILL.md` section 3 has the workflow; aie-kernel-loops `machine-model.md` describes the load-slot binding that the bank
annotations drive.

## Contents

- The model
- Gathers (lookup tables)
- Finding conflicts
- Planning a layout
- Case studies

## The model

- Data memory is 64 KB in four 16 KB regions (`0x0000`, `0x4000`, `0x8000`, `0xC000`). Each region has two 32 B wide
  banks interleaved at 32 B (AM027), so every 64-byte access uses both banks of its region. Two accesses to the same
  region in the same cycle conflict, and one of them waits (`MEMORY_STALL`). Place buffers at 16 KB granularity.
- The `__aie_dm_resource_a/b/c/d` qualifiers do not move anything. They tell the scheduler which accesses may share a
  cycle and bind loads to slots (aie-kernel-loops `machine-model.md` "Load-slot binding"). A wrong qualifier costs schedule quality, not
  correctness; the buffers' actual addresses decide the conflicts.
- The schedulers keep loads of one bank apart, not a store from a load. Only the first strategy that the post-pipeliner
  tries at an II also counts stores (un-annotated ones as every bank), and it fails where a loop is tight: then stores
  land anywhere, whatever their annotation. Count the bundles of the loop that load and store one region in the assembly.
- Causes, most expensive first: two streamed loads from the same region in one bundle; read-modify-write of an L1
  accumulator buffer, or spills / reloads (in the stack's region), next to streamed loads; gathers whose table copies
  share a region; DMA writes into a region the loop streams from; occasional loads and stores against a stream.

## Gathers (lookup tables)

- `load_4x64_lo / hi` (`vldb.4x64`, used by kmath's tables) read two copies of a table, `ab` and `cd` (lane mapping:
  `kmath/gather.py` "Activations through the gather LUT"). The two copies belong in different regions. When they share a
  region, every gather waits a cycle: the SiLU table activation of 4096 values stalls on memory for 1099 cycles per call
  instead of 159, and a GemmQ gate/up epilogue through the SiLU table takes 2290 cycles per call vs. 1753 scheduled (512
  gathers).
- mlir-aie's LUT kernels place their table pairs the same way (`AIE_BANK_A` / `AIE_BANK_B`, `aie_bank_placement.h`).
- The builder's own placement (`array.alloc`) puts the two copies wherever they fit, often in the same region (360 of
  1461 cycles a call in memory stalls on an IQ3_S down dequant, 47 with the copies apart: the GEMM 24% faster).
  `gemm.gemm_qd.place_around` places a dequantizing core whose format has tables: the copies first, in two regions,
  neither the one of the D objects (the core's own panels and D's DMA write there), then every other buffer in the
  region that holds the fewest; without room for that, first fit. First fit right after the tables stacks the weight
  objects and the scratch in one region (IQ2_S's down: 168 us a chunk against 157). Where the MAC cores fit no planned
  layout (m 96), `GemmQdOperator._dq_layout` pins the dequantizing core alone, by the same rule.
- `kmath.table_pass` takes the two copies as two pointers (for static tables: the bank sections below; with
  `table_arg`: two buffers of the core, each `ActTable.table_words` long).

## Finding conflicts

1. **Window counters** (the reliable check): put event0 / event1 around the region (with an operator switch such as
   GemmQ's `ablate=("ev_act",)`, or with explicit markers in the kernel) and set
   `ARTLITE_PROFILE_COUNTERS=33:34,33:33,23:23` (window cycles, window count, memory stall: see the profiling skill).
   Compare cycles per window with the region's static cycles (`measure_ii.call_cycles` on the same kernel). If they are
   equal, there are no conflicts. If the window takes longer and shows memory stalls, there are conflicts or spills.
2. **Which region**: the memory module's counters `m:77:77` .. `m:84:84` (`CONFLICT_DM_BANK_0` .. `7`, two per run).
   They come in near-equal pairs (the two banks of a region) and count the whole dispatch, not the window, so compare
   builds that differ only in the region of interest.
3. **The compiler remark** (`-Rpass-missed=aie-multi-slot-pseudo`, "missing-memory-bank") covers only loads that can
   issue on either slot. Loads into accumulators, gathers, and 2D / 3D walks are bound to a slot and never reported, so
   the absence of a remark means neither that loads are annotated nor that they are conflict-free.
4. **Where the builder put things**: the core's linker script `cores/<program>.ld` of the build's files
   (`artlite-cache unpack`; `cores.json` names each core's program and the design's buffer behind each symbol) places
   the buffer symbols at the core's addresses, where local memory starts at `0x70000`.

## Planning a layout

1. **List each loop's accessors**: every pointer the core loads or stores through (a tile that is loaded and stored
   every block counts twice), each copy of a gathered table, the DMA writing the next object of a FIFO or reading a
   finished one, a neighbour core writing into this core (GemmQd's dequantizing core fills the next D object), and the
   stack when the loop spills or calls.
2. **Assign regions**: any two accessors that can meet in the same cycle need different regions. With at most four
   accessors per loop, a zero-conflict assignment exists: one region each. With more, some must share; keep these
   apart, in this order: the core's own streams (they meet in every bundle), the core's streams and the DMA or neighbour
   writes, then the two sides of a tile that is loaded and stored every block (its halves in two regions, with blocks
   alternating between them: see the case studies). Attribute conflicts before moving anything: compile pieces out
   (GemmQ's `ablate`: `"mm"`, `"dq"`, `"act"`) and count per region. A count that is the same in every run is inherent
   to a loop, whereas a varying count points to a DMA interaction.
3. **Pin every buffer by address**, from the same buffer list as the L1 budget, so that the plan is the layout. A plan
   that does not fit must fail loudly or fall back to a measured alternative. GemmQd's planar plan returned "no layout"
   when the second table copy needed a separate region (64 bytes short at Gemma's T = 1024), and fell back to the
   builder's own placement of the whole core; adding a `mem_bank` to the two copies forced the MAC loop's streams into
   the same region (memory stalls rose from 0.99 to 1.41 M cycles per core and dispatch, making the MAC cores slower
   than the dequantizing core and adding 2% to Gemma's 8K TTFT). Shrinking the MAC stack to 1 KB (the deepest call uses
   ~320 B) let the plan fit, dropping stalls to 0.87 M cycles and recovering the TTFT.
4. **Verify** with the window counters: memory stalls inside the window should be near zero; then use the per-region
   counters for what remains.

Tools:

- **Pinned layouts**: `pin_l1_buffers` (`operators/l1_layout.py`) gives each core-tile ObjectFifo pool buffers of its
  own with an address (an edit of the design's split model); worker `Buffer`s take `address=`
  (`GemmQOperator._l1_layout`, `GemmQdOperator._place_plan`).
- **`Buffer(..., mem_bank=k)`**: the builder places the buffer in region k and the other buffers around it
  (bank-pinned before the rest). In a design that the builder places, a single such hint reshuffles the rest (step 3):
  either pin everything, or measure the hot loops after adding it.
- **Statics**: use the linker's bank sections, with the attribute after the declarator and one section per array:
  `alignas(64) static const uint32_t t_ab[N] __attribute__((section(".aie.bank0.t_ab"))) = {...};` (clang rejects the
  attribute list before the declarator). The cores' linker script gives `.aie.bankN` and `.aie.bankN.*` room in region
  N (`array.alloc` reserves it before placing buffers, and finds no layout where there is none). A library
  or fused ELF compiles the whole translation unit for every core and strips unreferenced sections; if tables share a
  single `.aie.bank0`, none get stripped and every table stays on every core (a qwen35 prefill core reserved 3712 bytes
  per bank instead of 1600, and a buffer no longer fit).

## Case studies

- **A Q4_K GEMM, the GemmQ MAC, planar GemmQd**: memory stalls halved, 8% faster; the GemmQ MAC went from 900 to 783
  cycles, 9% faster GEMM. In planar GemmQd MAC cores (3B Q2_K down), the builder's own placement put a k-tile's A and D
  objects in the same region (32% of the MAC window in memory stalls); pinning them (`gemm_qd.PLANAR_PLANS`) took the
  GEMM from 5.74 to 5.15 ms.
- **GemmQd's C tiles in halves** (`csplit`, plan g1s): a two-halves gate/up pass (m 96) loaded and stored each C tile
  in the same region, causing 220800 conflicts per tile, core and dispatch, identical in every run. Placing each tile's
  halves 16 KB apart (regions 1 and 2), with the `pats` walks pairing bands b and b + m / 32 block by block (the MAC
  loop has two stages, so a block's stores meet only the next block's loads), brought the conflicts in those regions to
  0 and the MAC memory stalls from 0.87 to 0.52 M cycles: Gemma E4B 8K TTFT 1.35% faster, Llama Q5_K_M / Q6_K gate/up
  2% faster. Split the scratch into two parts where that is what makes the pinned plan fit (`_l1_bytes`); do not change
  the C depth instead (one C object: -20% / +8% at two sizes).
- **A spilled constant reloaded next to a stream**: the dequant pair's dequant loop reloaded two spilled 64-lane
  constants from the stack (region 0) while pushing its output into X (also region 0): 114K conflicts per core and
  dispatch. `mac(accum(M), D, k128)` instead of `mac(mul(D, k128), M, ones)` needs no ones vector (4 reloads -> 2),
  which cut the conflicts to 31K and made the pair GEMM 1% faster (Llama 3B / Qwen 9B gate/up). The stack itself cannot
  move (`rejected.md`).
- **The MAC loop's C tile** (`gemm/mac.py`: loaded and stored every 16x16 block) adds ~16% memory-stall overhead to a
  GemmQd MAC window when the C loads and stores hit the same region (974 cycles per k-tile window vs. 792 scheduled). A
  second C tile in another region (`pingpong`, alternating k-tiles) removes it. This is free when the buffer already
  exists (such as gate/up's epilogue scratch), but not worth double-buffering a C object just for this (`rejected.md`).
  Alternatively, spread one C tile across two regions (its halves at `0x4000` -/+ half) and walk it so that consecutive
  blocks alternate halves (`pats` walks: band pairs (0, 2), (1, 3) block by block). On sd15's fp32 C at m = 64, this
  cut conflicts in the C regions from 15.9K to 0.4K cycles per 1280 x 1280 GEMM op and made the op 8% faster. It needs a
  two-stage loop (NS 2): with NS 3, a block's stores meet the loads two blocks later.
- **An object read in two parts, each part paired with another stream** (an m-64 A object's two k-tiles, each paired
  with a different B slot): split the object over two regions (two chained BDs: `aie2p-coding` `reference/dma.md`)
  so that part j sits in region 2 + j, and keep the other stream's parity (the op's command in B slot 0, so that k-tile
  i is in B slot (i + 1) % 2). On sd15's 16x16 GEMM, memory stalls dropped from 7.6 to 3.6 us, 12% faster per op; with
  the parity off by one, every k-tile conflicts. Where one object feeds several calls (a conv's rows, in two regions),
  order the calls so that their regions alternate with the B slots (the vision overlay's `ops.conv.ORDER2`, rotated by
  one in odd chunks of 9 taps: 37% fewer memory stalls).
- **Move a stream to the other load port when accumulator loads fill one**: the fp32-C MAC's 16 C loads can only use
  slot A. With both panel streams on slot B (`BInR<aie_dm_resource::b>`), B carries 36 loads for 32 MMULs (II 36).
  With the A pops of k-steps 4 and 5 named bank a one by one (`al::BInP`: one stream, `pop<R>()`) they leave on slot A
  beside B's: II 32 in the same stages and code. The two panel buffers must lie in different 16 KB regions; where they
  share one, those cycles stall and the block takes about as long as with every pop on slot B.
- **A bank annotation is also a scheduling hint**: the same addresses under another bank can change a loop's II by
  several cycles either way (on the fp32-C MAC, annotating the second 8-row panel's C loads as their own bank helps one
  port split and hurts another). Sweep annotations like pragmas, per caller, and again after a toolchain update.
- **The DMAs' region apart from the loops'** (the group attention, `prefill/attn/groups.py` `l1_layout`): two streams of
  two objects each, a group's K in the first ones and its V in the second ones. With a region per stream each loop read
  the object beside the one the DMA was filling (a channel writes 32 B every 4 cycles: a quarter of the loads waited).
  With both streams' first objects in one region and their second ones in another, the V arrive while the K are read and
  the next K during P V. Its o tile (16 KB, loaded and stored by the P V loop) is one buffer across a region boundary,
  each half walked by a pointer pair of its own, so that the loop's stores of one half meet loads of the other: memory
  stalls 173 -> 50 cycles a group, 2070 -> 1990 in all.
- **Two cores reading one block** (a neighbour's slot read directly: the DiT attention's partners) stall each other
  when they read it in the same cycles: its region serves one access a cycle. Keep them apart by the hand-over: the
  owner releases the block after its own first pass over it, and starts the next block only after the reader has given
  the previous one back, which bounds the lag on both sides (`dit/core.cc.jinja`, `_block`; giving it back later let
  the lag drift until both read together: 154 -> 363 stall cycles a block of 2500).
- **What shares a region matters more than one region per stream** (a GemmQ pair of m 64: X, A and two C tiles of
  alternating k-tiles): with both A objects in one region the DMA writes one while the loop streams the other; the two
  C tiles can share a region at no cost, because their loads and stores fall into different cycles. A0 | A1 | both C
  tiles | X took the memory stalls from 6 to 2% of the core's cycles and gate / ups 3 - 4% faster
  (`GemmQOperator._pair_layout`). Which A object lies beside a C tile counts too: the one whose k-tiles only load that
  tile (-2.5% an item), not the one whose k-tiles store it (0 to -0.4%).
- **Two D objects may share a region when only D is written beside a stream** (planar GemmQd, one C tile:
  `_place_apart`): 2 - 4% where the MMULs bind. The same move on MoE expert downs lowers the MAC cores' stalls
  (16 -> 6%) and makes the item 3% slower: the dequantizing core has its D objects at the same addresses, and there its
  stalls rise from 0.6 to 6% while it is the slower core. Look at every core that holds the pinned object, and at the
  busy time of each.
- **When the streams outnumber the regions** (double-buffered A and D, a C tile, DMA writes of the next objects), list
  per window which buffers the core streams (a hard constraint: never two in one region) and which ones the DMA writes
  (a soft constraint: keep them out of the streamed regions), then pick the fitting assignment with the fewest soft
  pairs. Crossing the pairs (A0 with D1, A1 with D0) keeps a window's two streams apart when a region cannot hold both
  D objects. Measure each candidate (pin by role and address in a throwaway patch of the design), each in a separate
  process, alternating.

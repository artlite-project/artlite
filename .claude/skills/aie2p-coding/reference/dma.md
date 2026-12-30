# DMA, ObjectFifo and BD limits

[ATB] and [GEMM-gen] tag the two GEMM papers (`papers.md`); SKILL.md section 8 has the hard limits in one table.

Walks:
- AIE2P DMA transformations (ObjectFifo `to_stream` / `from_stream`) work at **4-byte (i32)** granularity, with no
  sub-word unpacking, zero-stride replication or transposes. Pure data movement (transposes, deinterleaves, gathers)
  fits in ObjectFifo forwards when the element is >= 4 bytes; smaller types need DMA plus a kernel (`VSHUFFLE`).
  [GEMM-gen, mlir-aie `skills/aie-kernel-opt`]
- ObjectFifo walks are `TensorAccessPattern`s over one transfer (offset 0; `operators.design.stream_walk` builds one
  from (size, stride) pairs), with dimensions listed **outermost first**: sizes `[8, 3]` and strides `[1, 8]` mean
  `for i in range(8): for j in range(3): idx = i*1 + j*8`.
  [mlir-aie `programming_guide/section-2/section-2c/to_stream_transformations`]
- `artlite.iron`'s taps zero the stride of an outer dimension of size 1, so a parameterized length over a
  `[1, 1, d1, d0]` tap re-reads its first pass. Give that dimension size 2 and set the unit explicitly
  (`ChainPart(length_unit=d1 d0)`).
- A small-shape bring-up (`K == mtk`, one strip per fill) can be correct while the multi-window path (`K > mtk`)
  misdelivers. Verify layout changes at a shape with window refills, on the host first (`tests/dma_model.py`,
  `tests/gemm/test_dma.py`).
- Host-built BDs and task queues (overlays): memtile walks that hang the DMA and kill the firmware, pushes onto a full
  queue, tokens versus status polls, BD reuse: the **npu-overlay** skill.

Links and FIFOs:
- `cons().split` and `prod().join` offsets are in **elements**, not bytes.
- `split` cannot de-interleave: the link lowering cuts the memtile pool into consecutive segments. Deliver `[K rows | V
  rows]` from the shim and split at the boundary. Where equal parts' rows would be short runs of the shim,
  `l1_layout.interleave_pools` replaces the pool's DMA programs, for a split or a join: the whole side then streams row
  0 of every part, row 1 of every part, .. (Inkling's blend: runs of 576 bytes instead of 144, 274 us an item instead
  of 314). A `split` link writes its input segment by segment: the input FIFO's `from_stream` walks one segment
  (`offsets[i + 1] - offsets[i]` elements), and each output's `to_stream` walks that output's segment.
- A join's segments must match what each input sends per joined object. A mismatch (for example, a core object grown to
  two query blocks while the join's offsets still describe one) does not fail at build time; the dispatch hangs
  (TIMEOUT, state 8). An input may send its segment as smaller objects (a core's 288-byte chunks fill a 46 KB segment),
  and a one-input join's `from_stream` may interleave them (the `prefill.norm` hold design writes two groups' half
  panels into whole panel rows).
- A join streams each core's segment whole: the core's BD length is its object size, and the joined FIFO's
  `to_stream` applies per segment. To send part of a larger core buffer, make the object that part and pin the rest
  right after it (`pin_l1_buffers`; prefill attention's `qx`).
- A memtile has 6 S2MM and 6 MM2S channels, so a design that joins a seventh stream into one memtile does not build.
- A loop or a branch of a core must leave it holding what it held (`array.lower`), so two regions that a core must
  hold at the same time cannot stream separately; interleave them into one stream of pairs.
- Pool sizes (`iron.split`): a core end's pool has one object more than its core holds at most, so `acquire(2)` deepens
  a depth-2 pool by one (also with `cons(depth=2)`), while `forward(depth=3)` with `acquire(1)` still gives 2 objects
  (the FIFO's depth where the core takes none or the depth is 1). A consumer's declared depth is taken as it is where
  the consumers' depths differ from the producer's, so a core that holds both objects of a depth-2 consumer gets 2
  buffers when the producer's depth is another value (`decode.attn256_design`'s A forward: `A_FWD` = 3, consumers at
  2). `acquire(n)` says how many objects the core then holds: to hold two, use `acquire(2)`; one that asks for no
  more than the core holds is refused.
- A FIFO between neighbouring cores (without a walk, a repeat, a packet id or a second consumer) lowers to shared
  memory: a pool in one core's memory plus locks, with no DMA and no BDs (aie-kernel-perf-optimization
  `reference/restructurings.md` R12).
- FIFO depth: depth 2 on weights enables pipelining; depth > 1 on B / C can blow up program memory through unrolled
  worker bodies.
- `Runtime(seq, [...])` takes the FIFO ends of a sequence argument as a list (one per column or row), not as a dict.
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
  the same parity; the builder assigns channels (the ends with most BDs first, on the free channel whose half has most
  room: `array.lower`), and `prod(channel=)` / `cons(channel=)` pin one. A contiguous memtile pool
  (`model.Pool.contiguous`, set by `l1_layout.walk_pools`) is one buffer that one iterating BD per end walks: any depth
  up to the locks' largest value (63) in two BDs. Only `walk_pools` makes a pool contiguous.
- A pool's segments (`model.Segment`) can have locks of their own (`produce`, `consume`), so a DMA fills or drains an
  object piece by piece. A pool's `repeat` repeats a drain's segments one by one (segment 0 `repeat` times, then
  segment 1), so an object read in turn piece by piece many times needs a DMA program of its own
  (`l1_layout.ring_pools`: route ends and chains of its own, on channels the builder assigns).
- Shim BDs have 3 dims plus the outer repeat, and the innermost dimension holds at most 1023 words
  (`docs/development.md`, NPU pitfalls), so write long rows as `[n][512 words]`. `array.sequence.shim_walk` merges
  contiguous dimensions and factors one above 1023 where it divides into free dimensions, else raises
  `NotImplementedError` (the design has to split it). A gathered unit longer than 1023 words (32-row slices of 128 B per
  row = 1024 words) is sent as sub-units of 16 rows; the memtile then receives `[sub-unit][tile][row 16]`, and the
  consumer reads its rows in that order (`GemmQOperator.us`, the Q4 slot's dequant row permutation).
- A BD ends with TLAST, so a stream of control packets split over BDs (a page's slots) must hold whole packets in each
  BD; a packet that crosses the end is cut and the rest is misparsed (`paging.Pager.slots`).
- A core's DMA can stream into the core's own TileControl (a packet flow inside its switchbox: `paging.loop_flow`; one
  packet id on all 32 cores routes, because the flows never meet). `get_coreid()` returns `col << 16 | row`.
- A BD takes at most one acquire and one release (its two lock fields). For a buffer filled by two BDs in
  turn (an object split over two L1 regions, as in the vision overlay's `design.R23`), the first BD acquires the free
  lock and releases a lock that only the DMA uses, and the second acquires that lock and releases the full lock.
- Core BD walk sizes are 8-bit fields (at most 255 per dimension, the innermost in words; the outermost of three has
  none): `array.config.bd_words` refuses a larger one. A walk that is one contiguous run becomes a length-only BD; for
  long runs, write one BD per run.
- A memtile walk that reads past the 512 KB memtile hangs the dispatch (TDR, no error), for example a tensor at the
  top of the heap whose consumer reads whole fixed-size objects past its end (sd15's GEMM residual reads; `Gemm` asserts
  against it).
- A chained fill with more BDs uses up shim BD ids: keep each column's chains within 14 BDs (`b_chain` asserts it).
  It also lowers how many fills can be queued: 9 BDs a fill instead of 3 took a GEMM's queue from depth 2 to 1 and its k
  projection from 1.164 to 1.186 ms, while the same change made the q projection 23% faster (7.63 -> 5.90 ms).
- Shim BD iteration (word 6): `Iteration_Current` is bits 31:26, `Iteration_Wrap` bits 25:20 (= count - 1),
  `Iteration_Stepsize` bits 19:0 (= words - 1). A repeated task advances its base address on each execution, so one BD
  writes nh x nph consecutive objects (`txn.shim_bd(..., iteration=(step_words, count))`).
- A memtile BD's word 6 changes under the DMA: `Iteration_Current` (bits 28:23) advances each time the BD loads
  (AM029 DMA_BD0_6); writing the BD resets it, so a BD reused unwritten starts where it stopped (npu-overlay).
- A memory tile's DMA can be driven from the runtime sequence (`prefill.attn.ring.RingMemtile`: a FIFO's end on the
  memtile whose `task(Bd(..), runs=)` tasks, on buffers and locks of the design's own, start once per dispatch and are
  freed after the drains). A task's BD is any memtile BD (a walk of up to four dimensions, `iteration=`) and takes at
  most one acquire and one release (a lock between two BDs passes the turn).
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
- Packets that reach a shim's TileControl can write its BDs, locks and task queues. They come from the array (slave
  North n in packet mode, a slot for their id; a memtile joins North n only with South n, so they leave the core tile on
  the channel they arrive on) or from the shim's own MM2S channels. Slot 0 of the TileControl's slave port (0x3F200)
  routes the task-complete tokens: overwritten, every later sync waits until the hang detection.
- `moe.ctl`'s packets take the way through DDR: a core writes them (constant words from the
  host, plus addresses it computes) into its output stream, and they come back from DDR on the shim's MM2S. Route: the
  channel's slave port (MM2S0 = South 3, MM2S1 = South 7) in packet mode, a slot for the packets' id on an arbiter and
  an msel that no flow uses, and master Tile_Ctrl (0x3F000) in packet mode enabling that msel, with the header kept.
  `array.route` numbers the packet flows through a shim's switch upward from arbiter 0 and msel 0 (5 arbiters where
  several flows pass; the task-complete tokens' route takes arbiter 5, msel 3). A stream on the control route's arbiter
  and msel feeds its words to TileControl as control packets, whereas one on the same arbiter with another msel does not
  (`decode.route.check_route` reads the configuration and refuses the first case). A packet-switched ObjectFifo
  (`ObjectFifo(packet=id)`) shares the channel at no measurable cost. Its fills' BDs carry Enable_Packet and the packet
  id (word 2, bits 30 and 23:19, above the address's high bits); a host patch of a BD's address must keep them, or the
  first data word routes as a header and causes a TDR. The host writes the control route itself
  (`decode.route.control_route`: slot and master, two words).
- Order the DDR round trip with a shim lock (0x14000 + 16 n), not a firmware sync: the drain's S2MM BD releases it and
  the packets' MM2S BD acquires it (word 7), and both are pushed at once. From a core's release of the packets until
  the first 9 KB object of the BD they pushed arrives in its L1 takes ~2.6 us on 8 columns (~7.6 us with a TCT sync
  between drain and read).
- A stream of control packets into the TileControl takes 0.72 ns a word (8192 words: 5.9 us). A delay between two
  pushes of one channel is a task between them that repeats a BD of padding packets (`moe.ctl`'s wait); the padding
  writes words that no running BD uses, or a running BD's own words as they are.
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
  0xA0600 + 8 ch; the design has no option for it, so use a maskwrite (`npu_maskwrite32`) in the runtime sequence, with
  the FIFO's channel pinned by `cons(channel=n)`): a BD ends at the stream's TLAST (every shim BD sends one at its end),
  so a sender may send less than the object. A split's input BDs (one per part, each with its walk) each end on their
  part's TLAST. An expert GEMM's A strips use this: a strip without valid rows is sent as one 72-byte marker panel,
  which its core checks (`moe.expert_gemm`). Without FoT, such a short transfer hangs the dispatch.

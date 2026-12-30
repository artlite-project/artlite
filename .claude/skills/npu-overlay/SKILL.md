---
name: npu-overlay
description: Host-built transactions of Artlite's overlays (decode, vision, DiT) and new ops or command kinds on them. Load before adding an op or dispatch layout or sizing an overlay model's programs and buffers, and when a dispatch hangs, deadlocks at some sizes, returns stale or wrong output, or fails on XRT.
---

# Overlays: host-built transactions

An overlay is one static design whose cores run commands. The host builds each dispatch's transaction: the shim and
memtile BDs, the task pushes and the waits. Three sequencers build them:

| sequencer | overlay | protocol (read its module docstring before changing it) |
|---|---|---|
| `overlay.Sequence` | decode overlays (`decode.design`) | fills and drains per phase, `sync()` between phases, rolling retirement |
| `vision.seq` | vision overlay (SD 1.5, vision encoders) | ops in program order, a gate per op and column, tensors resident in the memtiles |
| `dit.seq.DitSeq` | DiT overlay (MOSS-Image's DiT and VAE) | tensors in DDR streamed through the memtiles, every handover a memtile lock |

Every rule below was broken by a new op at least once, and most of the failures appear only at some sizes or behind
another op. A first test that passes proves little; the checks in sections 1 and 3 catch what it misses.

Related: `aie2p-coding` `reference/dma.md` (BD fields, walks and limits), aie-kernel-perf-optimization
`reference/data-movement.md` "Task queues and transactions" (what tasks, waits and boundaries cost), `docs/paging.md`
(code pages), `docs/design.md` "Driver behaviour" (device heap, contexts, suspend).

## 1. Before writing an op or a command kind

1. **Check every reuse claim.** List the kernels, flows and BD patterns the op needs, next to those the overlay has
   (the design's flow list is in its `design.py` docstring). A mapping that needs a flow the static design lacks (a
   weight stream across the columns through the memtiles, a transposed walk) is a design change, not an op. An op
   whose kernel is new (a convolution, a GroupNorm, an attention of another head size) is a new operator inside the
   overlay, with its own page, tests and pitfalls.
2. **Count the bytes of each resource** before choosing tile sizes:
   - L1: 64 KB per core in four 16 KB regions, stack included. List every buffer of the op with its bytes and region;
     streams that one loop reads together go in different regions (aie-kernel-perf-optimization
     `reference/bank-conflicts.md`). An attention core's fp32 O, its K, V and Q slots and the score scratch did not fit
     64 queries per core; 48 did.
   - Memtile: 512 KB per column, shared with the overlay's rings, areas and page stores. A hi + lo A strip of 663 KB
     did not fit.
   - Program memory: the op's code against the room of a page (the vision overlay's 7296 B, the DiT overlay's ~12 KB:
     aie-kernel-perf-optimization section 5), compiled before the op is designed around it.
   - BDs: memtile 48 per tile (24 per channel parity), shim 16 per tile, within the ranges the sequencer reserves
     (`dit.seq.SHIM_BDS`, `dit.design.POOLS`, `vision.seq.B_BDS`).
3. **Evaluate every limit at the largest shape the model takes**, not at the test sizes. Every preset and aspect
   ratio, the longest sequence and both CFG branches give the largest strides, counts and passes:
   - shim BD: innermost dimension ≤ 1023 words, iteration step ≤ 2^20 words and count ≤ 64, 16 BDs;
   - memtile BD: strides and iteration steps ≤ 2^17 words, sizes ≤ 1023, at most 4 dimensions, length < 512 KB;
   - tasks a command pushes on one channel before a core can consume the first, against the queue's 4
     (`dit.attn.VPASS_MAX`);
   - a dispatch's time under ~1 s (the driver's TDR is 2 s); split long ops into parts (`dit.attn.VAttn.parts`).
   Then build every program of the range on the host, without the NPU: the sequencers raise `txn.HardwareLimitError`
   where a field overflows, and a loop over the presets takes about a minute. A limit found this way is a guard with
   a test at its edge, not a size the CLI refuses later.
4. **Memory and the platform**:
   - Programs live in the device heap: 512 MB per process, or 64 MB on Linux before 7.2. Sum the programs a run keeps
     (a DiT program is 45 / 94 / 185 MB at 1 / 2 / 4 MP; Qwen4's decode steps with DFlash2 154 of 2.1 MB). Keep them in
     `overlay.Transactions`, which gives up the least recently used for room (with `release`, a decode's steps: their
     buffers released, their words streamed: ~0.1 ms a run, against 10 ms and more to build a step again) and falls back
     to `overlay.Streamed`; a cache bounded by a count fills the heap. Build ahead only the steps that a position from
     the prompt's end on asks for (`ModelOverlay.keys`): every variant of a step with every pattern of its sub-steps
     would be 496 on Qwen4 with DFlash2, twice the heap, and those from position 0 on hold none of the 34 that run after
     a 295K-token prompt. The server answers before they are built: it builds one at a time while no request runs
     (`NpuModel.prepare`'s `later`).
   - On XRT, Windows' only backend, a command reaches at most 5 buffers. Allocate an overlay's buffers in groups
     (`Device.alloc_host_buffers`, `vision.images.ImageStore.alloc_group`) and count the XRT buffers one dispatch
     touches (`docs/install.md`, Windows).
   - A buffer that two owners share (one stage's activations reused by the next) moves when one owner grows it, and
     the other then rebuilds every program that names it. Size it before the first use
     (`moss_image.vae.NpuVae.prepare`).
5. **Write the op's order and fences down with its tasks**: which earlier drains its fills read (a fence), which
   weight tasks it pushes, and when.

## 2. Sequencing rules

- **Queue depth**: a DMA channel (shim or memtile) holds at most 4 queued tasks (`txn.QUEUE_DEPTH`) behind the one it
  runs (`Task_Queue_Size` counts the queued ones only: aie-rt's pending count adds the running one). A push onto a full
  queue is dropped (the builder's sequences poll `Task_Queue_Size` before a push where nothing proves a free slot:
  `array.sequence`), so the sequencers poll the channel's status for room first (memtile `0xA0660` / `0xA0680` + 4 ch,
  shim `txn.QUEUE_STATUS`). A BD is rewritten only once its last task has completed: a poll that reads at most k - 1
  queued proves all but the newest k pushed complete (`txn.QUEUE_POLL`), so with as many BDs as the queue's depth a poll
  for room frees 2 tasks, not one.
- **Issue order decides deadlock.** The transaction stops at a full queue or at a BD still in use until a task
  completes, and a task completes only once the cores have consumed it. A wait must never depend on a task that is
  pushed after it:
  - issue a phase's X fills and C drains before the bulk of its weight fills, and prefetch the next command and the
    first fills before a sync;
  - push a task that a core needs before the fills that the core consumes only after it: a full queue holds the
    transaction on those fills;
  - push weight tasks with the batch that consumes them. Weight tasks pushed up front for several batches deadlocked:
    the wait to reuse a weight task's BD needed fills that were pushed after it (a TDR at 1536x1024 only, the first
    size with three weight tasks);
  - with many tasks per column, issue them in rounds over the columns, with each round's drains before the next
    round's fills (issuing all fills first hung: a fill waited for objects that the core could take only after its
    drains). Where nothing deadlocks, the order still sets the speed: a column's fifth drain waits for room in its
    queue while the columns after it have nothing queued yet, and their cores stall on full output FIFOs, so the
    columns run one after another (a decode attention's projection with a key drain per slot after its four others:
    378 -> 1149 us a layer at 2 slots, back to 378 with the extra drains in a round of their own).
- **Fences**: the channels' queues run independently, so a fill issued after a drain can read DDR before the drain has
  written it. An op that reads what an earlier op of the same dispatch wrote waits for those drains (`Sequence.sync()`,
  `DitSeq.fence`, `vision.seq`'s `barrier` for data from other columns or DDR); queue its weight fills before the wait
  so that they keep streaming. Fences are cheap (the DiT's: ~2 ms of a 0.63 s step) and a missing one is silent: an op
  tested alone never shows it, and behind its producer it reads part old, part new data.
- **Broadcast consumers**: every consumer of a broadcast object must take it, in an order compatible with the other
  consumers. A core that skips a phase's objects skips them in the order in which that phase's core consumes them;
  otherwise each waits for an object the other holds back. Where a skipping core takes two streams in a fixed order
  (the decode overlay's attention cores: all of a phase's X objects, then its A objects), a phase whose main core
  interleaves them holds at most as many objects of the second stream as the skipping core's L1 FIFO has buffers
  (`A_L1`, 2): a third A object ahead of a pending X object fills that FIFO and stalls the broadcast (a TDR; the fix
  is two phases, `decode.hc`'s Engram combine).
- **A dispatch ends with every task it queued complete**: the next one rewrites the BDs from its start, and a task
  still queued would run with its words.
- **A step that needs the host midway** (a routing that names experts no slot holds) waits inside its dispatch
  (`moe.mailbox`): each shim streams a line of DDR into its own TileControl, and the line's words push the channel's
  next task, another read or, once the host has changed one word, the tasks held back. A dispatch per answer costs more
  and on Windows loads the code pages again each time. Three rules:
  - the wait ends by itself (a list in DDR whose last entry goes on), well inside the hang detection, and what the
    array then reads is valid memory;
  - the host sums the time the array may have waited; past its own, shorter bound the step does not count and runs
    again, so its state is double-buffered or put back;
  - until its last answer the host makes no call that waits for the running dispatch: another submit, or an unmap of
    memory the NPU reads (the driver waits for every running job).
- **Tokens versus polls**: a memtile's task-complete tokens reach the firmware only if the design's (never run)
  runtime sequence awaits a task on that memtile (`wait=True`): `array.lower` routes those tiles' alone, and a sync on
  another memtile's token waits forever (`vision.array`, `decode.design`'s window probe). Wait for a channel by
  polling its status register rather than by a token: the hangs that killed the firmware waited on tokens, while TDRs
  inside polls have recovered. A task carries a token only where a wait uses it (one wait on a channel's last task
  covers the others; `Txn.set_token` patches the push). A wait takes the channel's next token, whichever task issued
  it: wait in the order of the pushes. A wait for a task pushed after an unawaited one with a token returns at that
  one's token, and the BDs it frees are rewritten under the running task (a hang). A part that rewrites its own BDs
  while earlier tasks hold tokens (`fused.repeat`'s regions: QSA's bands) pushes its tasks without one and polls its
  channels idle (`repeat.poll_idle`).
- **Memtile walks**: give a contiguous walk as a linear BD and drop dimensions of size 1 (`vision.ops.common.dims`,
  `dit.gemm.mdims`; `dit.seq.check_mem_bd` refuses them). The same contiguous transfers as dims
  (`[(288, 1), (6, 288)]` with an iteration, `[(288, 1), (6, 288), (4, 1728)]`) hung the DMA and left the NPU's
  firmware dead (`smu cmd 4 failed`, `Access power failed` in dmesg: only a reboot recovers); as linear BDs they run.
- **BD reuse and iteration state**: a memtile BD's `Iteration_Current` advances each time the BD loads, and only a
  write resets it (aie2p-coding `reference/dma.md`). A BD reused because its words match starts at the step where its
  last task stopped. A sequencer that reuses BDs tracks each BD's step and rewrites one whose step differs
  (`DitSeq._mem_bds`; the library assembler rewrites every BD with an iteration). The output is wrong only at sizes
  where a BD is reused at another step (of the VAE's test sizes, 832x1248 alone).
- **Addresses**: shim BDs carry final addresses (paddr + 0x80000000), and a patch of a BD's address keeps its packet
  bits (aie2p-coding `reference/dma.md`). AxQoS stays 0 (AGENTS.md).
- **Coherence**: host writes reach the NPU through a clflush before the dispatch (`OverlayDevice.flush`) or
  `memory::stream_copy`; NPU writes are fetched before the host reads them (`docs/development.md` "NPU pitfalls").
- **State across phases**: a phase may read what the one before left in L1. An MoE's experts take the router phase's x
  panels and 1 / rms (`decode/design.moe.cc.jinja`), so no phase that brings an input may run between the two; a
  message product there ran without a hang and put every later layer off. Check a reordered step by its outputs (states,
  records, logits) against the plain step's from the same inputs before timing it.
- **State across dispatches**: the cores' positions in their streams persist across dispatches (`vision.seq`'s NOP
  parity), and what a design keeps on the array beyond its configuration (pages, memtile stores) is gone after another
  context has run or was created or the device has suspended (`OverlayDevice.set_prologue`), or after the dispatch of a
  design that shares the context (`OverlayDevice(op, beside=...)`: a drafter's; `artlite.swap`).

## 3. Checks on the host

- The sequencers' own checks before a transaction reaches the NPU: `DitSeq.finish` (every flow's bytes in equal its
  bytes out, every memtile lock ends where it started, every walk stays inside its memory with no dimension of size
  1) and `txn`'s field checks (`HardwareLimitError`). A new op keeps them complete: a flow or lock the checks do not
  know about is a hang they cannot see.
- `txn.verify` (`ARTLITE_VERIFY_TXN=1`) replays the shim queues from the words, which do not show the tasks that the
  array pushes (`Sequence.device_task`: an MoE step's experts) or the ones that locks retire (`vision.seq`): the
  sequencers pass `queues=False` for such a transaction, and a script that verifies its words has to as well.
- The decode overlays: the counts a core takes after an X object come from `decode.counts` (the model cores' skip
  rules, the main core's input objects), and `tests/decode/test_protocol_model.py` walks every app's steps of 1 ..
  SLOTS slots on the fake device against the host's pushes. A new phase kind, flag or core takes its counts from
  `decode.counts` and its walk in `tests/decode/protocol_model.py` (`MainCore` mirrors `hbegin`).
- Balance checks cannot see a push-order deadlock. Replay the transaction's pushes, waits and lock handovers against
  queues of 4 and cores that consume their objects in order: a wait that no earlier task can satisfy is a deadlock.
  Replay at the size with the most tasks per channel, not at the test shapes.
- A DiT dispatch issues an op once per state of the sequencer and replays its words elsewhere (`dit.pieces`: a 1024²
  step's program in 0.3 s instead of 4). So an op's `issue` takes everything from the op's fields, its keywords and
  `DitSeq`'s state, its addresses go to shim BDs only (as base + offset), a keyword that is no address is in
  `device.VALUES`, and a new field of `DitSeq` that changes later words belongs in `DitSeq.state` and `load`.
  `tests/dit/test_pieces.py` compares replayed and issued words: add a new op to its sequences.
- A qwen35 step copies the parts it shares with the steps built before it (`Sequence.part`: Qwen4's 154 with DFlash2 in
  2.9 s instead of 16; the attention's sub-steps, which differ in most of them, are issued). So a part's `issue` takes
  everything from its key and the sequencer's state: what else its transfers depend on (buffers taken in turn, a chain's
  slots) goes into the key, a new field of `Sequence` that changes later words into `Sequence._state` and `Piece`, a
  transfer that a run patches into `overlay.PatchRows`. `tests/test_overlay.py` and `tests/decode/test_programs.py` compare
  copied and issued words: add a model whose parts take a new form.
- Never run a new pattern of host-built memtile BDs on the NPU before these checks: a hung memtile DMA can need a
  reboot.

## 4. Tests that catch these failures

- Each op bit-exact against a numpy emulation of the cores' arithmetic at:
  - a shape with refills (more than one window, strip or pass) and unequal strips (a last strip of fewer bands);
  - the largest size within each guard (a test at the edge of `VPASS_MAX`-like limits);
  - behind its producer in one dispatch, never only alone (fences);
  - a size where some BD is reused at another iteration step.
- A model's pipeline test runs twice in one process: a second run reuses every program, cache and shared buffer.
  Poison shared buffers with random bytes (bfp16 panels also with 0xFF: a block exponent of 255 makes every lane that
  reads it a NaN) and compare every downstream state, not only the final output.
- The smoke suite on both backends (`ARTLITE_BACKEND=xrt pytest tests -m smoke`) and a model run on a 64 MB heap
  (with its drafter: its speed too) before a stage that adds an op or a program cache closes.

## 5. Finding the op of a hung or wrong dispatch

The npu-debugging skill has the method: the DispatchError's notes (the transaction's operation, the array's state at
the hang), what is safe to read, the ladder down to a core's instruction. Overlay-specific:

- `txn_op_idx` names an op only if each op's first operation index is recorded while the transaction is built.
- Split the dispatch: each command alone, then pairs. An op that passes alone and fails behind another lacks a fence
  or reuses a BD at a stale step; one that fails only at some sizes breaks the push order or a BD field.
- For wrong output, compare op by op against the emulation at the failing size, and look at the pattern: an earlier
  op's values mean a missing fence, data shifted by one step means a BD's iteration state, a single 64-byte line of
  old data means a missed flush.

---
name: npu-debugging
description: Find why an NPU dispatch hangs (TDR, DispatchError TIMEOUT state 8) or returns wrong, stale or varying output, down to a core's instruction. Load on a hang, a stuck core or amdxdna errors in dmesg, and before writing a debug build, a probe transaction or a cut dispatch.
---

# Debugging hangs and wrong output on the NPU

Related: **npu-overlay** (host-built transactions: the rules whose breaking causes most hangs, and section 5's bisection
of a dispatch), **aie2p-coding** (section 9: toolchain traps and miscompiles, section 10: the stack), `docs/design.md`
"Error handling" (DispatchError's attributes), `docs/paging.md` (code pages).

## 1. Safety

- Never write a nonzero shim BD AxQoS (AGENTS.md).
- `smu cmd 4 failed` or `Access power failed` in dmesg: the firmware is dead. Stop NPU work; only a reboot recovers (a
  driver reload or a PCI remove and rescan reruns the probe, whose first SMU command, the NPU's power-off, keeps
  failing).
- Ending a process that holds a context (Ctrl+C, `timeout`, SIGKILL, a crash), mid-dispatch included, is harmless: on
  the file's close the driver gives its jobs 2 s, then destroys its contexts. The exception: out-of-tree xdna-driver
  builds older than PR #1780 wedge the NPU until a reboot when a process ends without destroying its contexts (a kill,
  a crash, `os._exit`; Artlite's normal exit destroys them) while the device is runtime-suspended (power/control
  `auto`, idle 5 s) and another process holds a context. Linux's in-tree driver and newer xdna-driver builds are
  immune. A second exception, on every driver: a kill during a dispatch that never ends by itself (its tasks wait for
  the host without a bound) often fails the next process's first dispatch.
- `Failed to alloc dev bo memory, ret -28` in dmesg is no failure: a hole that the runtime's map of the device heap
  showed free held a context's command buffers (or a finished job's last reference), and the runtime gave up kept
  programs and tried again (`shim_xdna/device.h`, `allocate`). A `HeapFullError` after it is one.
- Read only registers that `xaie2pgbl_params.h` names (`artlite.npu_regs`, whose constants `tests/test_npu_regs.py`
  checks against it). A read of an address with no register (AM029's Versal Core_Status 0x38004; a memtile counter past
  0x9102C) is answered with a bus error, and so is a read of the 8 KB bank of program memory that a running core fetches
  from. What it does [measured]:
  - in columns 0 to 3 the driver's register read (`read_aie_reg`, `OverlayDevice.read_word`) halts the firmware: only a
    reboot recovers. A transaction's read (maskpoll, maskwrite, an address patch) loses its dispatch, and the next one
    works; the report has fatal error type 0xc, exception type 0xd, and its `txn_op_idx` is the operation with the bad
    address;
  - in columns 4 to 7 the read returns 0.

  A write to an address with no register, or to the bank that a running core fetches from, is lost. The sign of a bad
  access that ended nothing is the tile's sticky event AXI_MM_SLAVE_ERROR: core 58 (0x34204 bit 26), memtile 138
  (0x94210 bit 10), shim 64 (0x34208 bit 0). A core's data memory (0 .. 0xFFFF) reads safely, and so does the
  program memory of a core that is done or that nothing can wake. Register reads beside a running dispatch are harmless
  (measured: 896 reads in ~52 ms, outputs bit-identical).
- The firmware's own log names the address of such a read: write 4 to `fw_log_level` and 1 to `fw_log_dump_to_dmesg` (in
  `/sys/kernel/debug/accel/<PCI address>/`, xdna-driver's module) before it happens. In `Type: 12, Arg: 0x72238004` the
  argument is (column << 25 | row << 20 | offset) + 0x70000000 for a transaction's read, + 0xD0000000 for the driver's.
- Never call `HwContext.coredump()` yourself: the firmware stops a running context to dump it (measured: a 132 ms
  dispatch dumped at 1 ms ended in a TDR), and a dump after a TDR that kept none shows the array after its reset and
  hangs the context's next command. The driver's own dump at its hang detection is safe (section 2).
- A probe ends inside a poll that the TDR can reach (a TDR inside the transaction's own sync recovers; a dispatch that
  ended with shim fills stuck hung the firmware past a driver reload). A cut dispatch also drops the weight runs of the
  phases it cuts: a cut that leaves a weight stream pushed hangs by construction, so every cut of such a series tests
  nothing.

## 2. The hang report

A hang ends in `DispatchError ... TIMEOUT (state 8)`, and dmesg says "TDR timeout detected" (the driver's hang
detection, `tdr_timeout_ms` 2000: ~6 s after the dispatch in the tests). Its notes, from every runtime (`Program`,
`OverlayDevice`, `FusedOperator`, `Library`):

1. Where the firmware was: `txn_op_idx` (`txn.hang_note`: the operations around it and the last sync before it, with
   its tile and channel; a fused program: the configuration and runlist entries; a library: the item and entry). It is
   the last operation the firmware ran (a hang inside a poll reports that poll); 0xFFFFFFFF: none reported.
2. The array's state (`artlite.coredump`): per core its status, PC and LR as functions of its ELF or of the code page
   it runs, its stack use and page; per DMA channel that is not idle its state, stalls, errors, its current BD and the
   lock that BD acquires with the lock's value; the locks that hold a value; the instructions around a stalled core's
   PC. Tiles with the same state share a line.
   - From registers by default: a wait still running after `ARTLITE_HANG_DUMP` ms (1000; 0: off) reads
     `npu_regs.hang_registers` of every tile, ~0.15 s, plus the words a design names (`Program.watch`: the code pages'
     state words, set by `OverlayDevice.watch_pages`).
   - From the driver's dump with `sudo scripts/npu-coredump on` (xdna-driver's module, firmware 7.x; device-wide until
     the driver reloads): at its hang detection the driver keeps every tile's memory and registers (1 MB a tile,
     read in ~30 ms; the context runs again afterwards). The report then adds program memory against the ELF and the
     page the slot really holds, and the state keeps the data memories.
   - Saved in the cache (`hangs/` of the toolchain's directory, the last 8): `python -m artlite.coredump FILE` reports
     it again (`--design DIR`: names by another build); of a dump, `--buffer NAME` prints a design buffer's words on
     every core that places it (debug state words) and `--words COL,ROW,ADDR,N` any tile's.
   - "no array state" in the note: Linux's own driver or XRT (no tile reads), or both sources off.

Reading it:

- A design's rest state shows waits too: cores waiting for their next command, MM2S BDs waiting for a free slot. The
  hang is the wait that has no counterpart in the rest state: after a dispatch that worked,
  `coredump.report(coredump.read(dev.read_word, columns=N), dev.designs())` (N: the design's columns) shows the rest
  state. Follow the hang's wait: a lock acquire to whoever releases that lock (a core or a DMA channel in the report),
  an S2MM "no data comes" to its stream's source, an MM2S "the stream takes nothing" to its consumer.
- A core's lock and memory stalls name the tile: its own (E), or the one south, west or north of it. Its `acq #N`
  numbers the south, west, north and own tiles' locks from 0, 16, 32 and 48 (`acq #0x31`: its own lock 1); a memory
  tile's BDs number the west, own and east tiles' from 0, 64 and 128.
- The PC is a few instructions past a stalled one (measured: an `acq` at 0x140, PC 0x15a): read the 0x20 bytes the
  report disassembles before it.
- A BD acquire of `>= n` holds while the lock is below n; `== n` (a positive value in the BD) until it is exactly n.
  "holds 4: granted" on a stalled S2MM means the wait is for data, not for the lock.
- DMA errors (`npu_regs.DMA_ERRORS`): "BD invalid" is a task that started or chained into a BD whose valid bit is
  clear (never written, or overwritten); a task queue overflow is a push into a full queue (4 tasks).

## 3. The ladder

1. The transaction: `txn_op_idx` names the op and its column; record each op's first operation index while building,
   so the index names the op (npu-overlay section 5).
2. The array: the report, as above.
3. The protocol (decode overlays): `tests/decode/protocol_model.py` walks a step's pushes against the objects each
   core takes (`decode.counts`). A count that differs is a host-side failure: extend the model rather than probe the
   NPU.
4. The code: the core's function at PC. A paged core (decode overlays): rerun with `ARTLITE_PAGE_CHECK=1`. Its build
   sends a call of an entry the loaded page lacks to a stub instead of address 0 (the startup code, a hang), and the
   host raises after the dispatch with the core, the page and its entries (`paging.traps`).
5. Program memory (a dump): "program memory differs from the ELF" is code overwritten or stale; "the slot holds page
   X, not page Y" means the state word and the code disagree (a page written while the core fetched, or a stale page
   after a configuration: `docs/paging.md`). The 8 KB bank that a running core fetches from reads as zeros: the report
   does not compare it, so a core in an endless loop can hide such a fault.
6. The stack: "SP OUTSIDE its stack" is an overflow (aie2p-coding section 10: the parity signature in a neighbour's
   buffer) or a miscompiled frame or call.
7. Bisect the dispatch: each command alone, then pairs (npu-overlay section 5).

A dispatch that hangs only after a pause: the idle NPU powered down (on Linux 5 s after its last job with
`power/control` `auto`), and the context came back with its configuration alone. What a design keeps on the array
across dispatches is written again by `OverlayDevice.set_prologue`; test with an 8 s sleep between two dispatches and
`power/control` `auto`.

A paged design that hangs now and then, its cores waiting for a page (`pg_request`), the memtile's page channel on an
invalid BD and no prologue in the report: something took the page store without the host noticing. The creation of a
hardware context does (any process's, before its first dispatch: `turn::NewContext` counts it), and so would any new
path to the driver that takes no turn. Reproduce it with a second process that only creates contexts beside a loop of
decode steps.

## 4. Wrong output

- A change that keeps the arithmetic order gives identical bits (AGENTS.md): compare bit for bit against a build of
  the commit before (a `git worktree`), on the same input, before reading tolerances.
- Localize by stage: per layer against the model's CPU reference, per op against its numpy emulation at the failing
  size. The pattern names the cause (npu-overlay section 5): an earlier op's values, a missing fence; data shifted by a
  step, a BD's iteration state; one 64-byte line of old data, a missed flush (`docs/development.md` "NPU pitfalls").
- Output that changes between runs: a broken `__restrict` promise (aie-kernel-loops), a host write not flushed, or a
  missing fence.
- Output that changes when a dispatch boundary moves (the same work in more or fewer dispatches): rerun in `turbo` and
  read the error's size. Words that a gated dispatch end loses or repeats (aie2p-coding section 2) give garbage or a
  consumer that waits forever, and vanish in `turbo`; an ulp that stays in `turbo` is arithmetic, not lost data.
- `IO_PAGE_FAULT` from amdxdna in the kernel log: a DMA address outside the process's buffers (a wrong address or
  layout). With a numpy or CPython crash after it (`flags=0x0027`, a write): the NPU wrote past a host buffer
  (`Program.dispatch` refuses a buffer smaller than its ArgSpec; transactions are sized by their builders and not
  checked). Where such a write lands on mapped memory there is no fault, only heap corruption.

## 5. Debug builds and probes

- No scalar float in debug code: AIE2P has no scalar floating point, so a float `+=` becomes a compiler-rt call
  (`__addsf3`), which costs program memory and stack and caused a hang of its own. Count in integers.
- Poison only data outputs, never the objects the cores parse (commands, counts, metadata): a core that reads poison
  takes another branch and hangs elsewhere.
- Debug state words go to a placed buffer in the core's data memory, read with `OverlayDevice.read_word` or from a dump
  (`--words`), never to new registers.
- A debug build changes the rendered source, so the cache builds it apart from the release one; nothing stale runs.

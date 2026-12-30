# Measuring on the NPU

Where a design's time goes, measured on the hardware rather than inferred from schedules.

## Contents
- Timing hygiene
- Comparing against another commit
- Ablations
- Per-core event windows and counters
  - compiled operators (profiling skill)
  - designs driven by host-built transactions (overlays)
  - the firmware's timeline and stream stalls
  - which counters to program
  - reading the numbers
  - attributing a core's counts
- Reading core L1 from the host
- The core's timer in a kernel
- What does not work

## Timing hygiene

- Run one NPU job at a time, and each variant in a separate process: switching to a HW context reloads its PDI
  (~2.2 ms for a decode overlay's 0.56 MB PDI, ~0 for a library's empty one). For variants that differ by less than
  run-to-run noise (~±1 ms on a 30 ms chunk), run two instances in one process and alternate them.
- Time an operator in a library program or as `FusedOperator(expand_load_pdis=False)`. By default, a single-op
  `FusedOperator` reloads its PDIs on every dispatch (+0.8 ms for a 32-core attention design), which costs more than a
  `ConfigureOp` does in a library. A `fused.Library` needs two operators at least (with one, its load fails on
  "configurations alternate between two PDI loads"): to time one operator, add a second.
- Time it at the item size and on the columns that the program runs, or something else may bind it: in items of 256
  tokens the starts hide the kernels of Inkling's output gate and router norm (1024 tokens as four items 0.255 and
  0.256 ms, as one 0.190 and 0.160), and one column alone has the whole DDR port.
- Take an item's time as the slope between two long runs, (t(72 items) - t(8 items)) / 64: a library call's time moves
  in steps of about 0.25 ms, so 1 against 9 items hid a gain of 48 us of 158. An attention item also has a fixed part
  that differs by about 1 ms between kernels: take a cache group's time as the slope over the history.
- Report the median and p10 over several reps. Desktop DRAM traffic shifts end-to-end time by ±15%, and a memory-heavy
  CPU job slows DMA-bound NPU work by up to 40%. Check `top` for a busy CPU first.
- With an operator that reads short scattered rows, record how much of its host buffers is on 2 MB pages
  (`AnonHugePages` in `/proc/self/smaps`): the kernel gives them only while it has free 2 MB blocks. A gather whose runs
  lie on a page each takes more than twice as long on 4 KB pages (`data-movement.md`, "Lay out a gathered output in
  blocks of a few rows"). Dropping the page cache and compacting the memory (`/proc/sys/vm/drop_caches`,
  `compact_memory`) brings them back.
- The AIE clock runs at 1.81 GHz in turbo regardless of what the kernel does, so seconds = cycles / 1.81e9. (The H
  clock the driver reports is a lagging average, not the actual clock.)

## Comparing against another commit

Run the other commit's code from a git worktree in the same session, in processes alternated with this tree's
(absolute numbers drift by ±5% between sessions). A small launcher removes the editable install's import finder, puts
the worktree's `src` first on the path, and links the current native module into it. Keep the worktree in the
scratchpad and remove it afterwards (`git worktree remove --force`).

## Ablations

An ablation compiles one piece of work out and runs the real design. full - ablated gives that piece's cost including
its interaction with the DMA (a standalone kernel can hide behind a stream that the full design keeps busy).

- Implement ablations as operator parameters that change the rendered kernel or the core program. Examples:
  - `GemmQOperator(ablate=("ev_kt",))`;
  - the decode overlay: `DecodeOverlayOperator.ablate = ("strip",)` (drops the helper's input strips);
  - in a host-built transaction, leave work out of the transaction, such as the syncs between phases or the attention
    phases (the Gemma decode step takes 57.0 ms in full and 55.4 ms without both, which equals its bytes at 56 GB/s;
    the syncs and attention phases account for the difference).
- The empty kernel gives the DMA floor. If empty ≈ full, the operator is DMA-bound: work on bytes and streams
  (`data-movement.md`), not on II.
- Ablated builds produce wrong results: never compare their outputs.
- **A pinned L1 layout can have a floor of its own**, which hides what an ablation would gain: without its
  dequantizing by a gather table, a down of Inkling's experts gains 0% with the dequantizing core's buffers pinned
  (0.270 ms a chunk with and without it), 18% where the builder places them (0.286 -> 0.235). Ablate with both
  placements.
- **Price a broadcast before building it** (rows that every column reads for itself): let one column read all of them
  and the others only what they cannot do without. The step still waits for the full column, so what it gains is the
  DDR traffic; the broadcast's own waits come on top. Doubling the reads does not tell: it loads the cores too. Where
  the runs are short, their count binds and not the bytes, and the one channel left has as many as each column had: of
  the 135 us that an item of Inkling's blend would spend on gates in 32-byte runs, one reader for all eight columns
  saves 30, the same bytes in 2 KB runs 86. So its GEMMs write them packed (`plan_phase(panels=True)`).
- **A library program** (`fused.Library.run`): drop every item of one operator kind and time the rest. The difference
  is that kind's share, including its `ConfigureOp`s (e.g., a Gemma prefill chunk broken down by operator kind).
- **When the ablations add up** (full ≈ floor + piece A + piece B, e.g., gate/up's 1.18 ms ≈ 0.81 ms DMA floor +
  0.29 ms MAC + 0.12 ms epilogue), the stages run one after another instead of overlapping. Reducing any single stage
  then saves only that stage's time: cutting the gate/up weight bytes by a quarter sped up the GEMM by 5% and the chunk
  by only 0.6%. Find what serializes the stages (lock stalls in the windows, buffer depths, an epilogue that blocks
  the next pass) before cutting bytes or cycles.
- Typical harnesses: a decode step with transaction pieces left out; one prefill GEMM with `"dq"` / `"mm"` / `"act"`
  compiled out, plus its cores' window cycles and stalls from the profiling hook.
- **Break a step down by phase kind before any ablation**: build once with a main core that closes a window at every
  new object and opens one wherever a metadata word requests it (the host marks the phase kind of each run). That single
  build gives a table of phase kinds vs. S (in ms, summing to the step time). On the 27B at 1K, going from S 1 to S 8
  adds 25 ms; the GDN step and the attention account for +8.7 ms and +8.5 ms of it, in windows where the weight stream
  waits, and `down` adds +3.9 ms from its input's bytes. Earlier ablations had pointed at the wrong pieces. A window
  that ends at the next dispatch (the last phase) includes the host's time between dispatches: measure the host's time
  separately.

## Per-core event windows and counters

The kernel marks a region with `event0()` at its start and `event1()` at its end. The core's performance counters
count the cycles between the two events, the occurrences of an event, or the cycles during which a level event is
high. The readout is a 32-bit delta between two reads; it wraps, so take it modulo 2^32.

### Compiled operators (runtime sequence in the design)

Use the **profiling** skill: `ARTLITE_PROFILE=1 ARTLITE_PROFILE_COUNTERS=33:34,...`. It injects the counter setup into
the runtime sequence and reads the counters after sampled dispatches.

The hook does not apply in a fused ELF. Instead, emit `npu_write32(reg, value, column=c, row=r)` in the operator's
sequence (`prefill.attn.AttnOperator(ablate=("ev_<region>",))`) and read `fused._ctx.read_aie_reg` around a dispatch,
with `FusedOperator(expand_load_pdis=False)`: an expanded PDI load ends the ELF with an array reset that zeroes the
counters.

To read each core's counters for every item of a library program (e.g., a prefill chunk's items), run the items one
per dispatch (`Library.run([item])`; each piece starts with an array reset), using an `Assembler.assemble` that writes
the counter zeroing and control words right after the item's configuration and zeroes the control words after the
item's run (which ends by waiting for its outputs). The counters stop there and can be read at leisure.
ACTIVE - LOCK_STALL - STREAM_STALL per core and item gives each item's standalone compute time (with no overlap with
the next item); for a 1024-token Qwen3.5 9B chunk, the 1272 items take 4 s.

### Designs driven by host-built transactions (the overlays)

These have no design runtime sequence, so the profiling hook does not apply:

1. **One region per build.** Wrap each candidate region in an RAII marker that fires only for the selected region, so
   every build runs the same code:

   ```cpp
   template <int K> struct Win {
       [[clang::always_inline]] Win() { if constexpr (K == WIN) event0(); }
       [[clang::always_inline]] ~Win() { if constexpr (K == WIN) event1(); }
   };
   #define CLK(k) Win<(k)> win_   // at the top of a region's scope
   ```

   Example: the vision and DiT cores' `win=` (their regions: `vision.core.WINS`, `dit.core.WINS`). Spans across
   kernel calls use explicit `event0()` / `event1()` at their two ends. The decode overlay has no such build: the
   timeline's `--pc ROW:FUNCTION` counts a function's cycles in the build as it runs.
2. **Count them with the timeline** (below): `python -m artlite.timeline --counters 4:33:34,26:26 -- artlite-cli ...`
   programs those pairs on row 4 of `--cols` in every transaction and reads them after each dispatch, with
   `--gate CLASS` only during that class's segments.

Useful harness switches: the region and position to window, memory stalls instead of lock stalls in counter 1, the
step without its syncs, and conflicts on two banks (memory-module counters).

### The firmware's timeline and stream stalls

`python -m artlite.timeline [options] -- COMMAND [ARGS]` runs a command (`artlite-cli`, `artlite-bench`, a script)
with the overlays' sequencers instrumented and prints, per kind of dispatch (the function that built its transaction:
`QwenOverlay._build_hc(S=4, lm=True, b=0)`), a row per class of segments. A segment is the work between two syncs of
`overlay.Sequence` (a vision or DiT op), named by the code that started it (`Attn256Overlay.gemv_phase(gdn_out)#0`,
`MoeTransfers.build#2`; a DiT op also by its shape, `_program:gemm 3072x9216`). Its transaction writes a user event
into a tile's `Event_Generate` at each segment's start, after its operations are issued and at its end, and one tile's
counters per class count those cycles; the module's docstring has the method. Per class it prints the time, the
firmware's issue time and its wait for the class's work (a decode phase's at the next sync; a vision or DiT op's in the
later ops' waits for its completion or its pushes, its own waits being part of its issue), the bytes the segments push (the host's from the transaction's BDs, the array's from the control packets it reads back),
their time at the port's rate (`--rate`, `artlite-probe`'s DRAM rate) and the time over it. It keeps no other
dispatch out: the counters are zeroed inside the transaction and read as it ends, and a dispatch whose counts do not
match its segments (another hardware context ran in between: a drafter's) is discarded and counted. A vision
encoder's networks are built in the process, as at a cold load (their cached transactions carry no timeline).

- The classes' sum falls short of the dispatch by the firmware's start and end; "implies >= N MHz" bounds the clock
  (a dispatch's cycles over its wall time).
- **Bytes are priced at the segment that pushes them.** A column-major weight run (`ModelOverlay.weight_run`: a
  column's task covers several phases), a phase's weights queued before its sync, and the array's pushes go into an
  earlier segment than the one whose cores read them, so a pushing segment runs far under its bytes ("over" < 0) and
  its readers over theirs. Compare "over" across the classes of a layer together, and the dispatch's total.
- The device's times are those of a plain run, the host's are not: after each dispatch the tool reads about three
  registers per class (~20 us each) and, at a transaction's first dispatch, parses its words. Choices that follow the
  host's timing (a drafter's tokens per step) may differ from a plain run's, so compare kinds of dispatch, not tokens
  per second.

The shim tile's two counters on a channel's level events show what stalls the channel (`--shim STREAM`, every
column's). For an MM2S channel: `MEMORY_STARVATION` (36 / 37: it waits for DDR, so the port is the bound) and
`STREAM_BACKPRESSURE` (32 / 33: the array does not accept its words). For an S2MM channel: `STREAM_STARVATION`
(30 / 31) and `MEMORY_BACKPRESSURE` (34 / 35) (`npu_regs.SHIM_CHANNEL_STALLS`). Together with the transfer time (bytes
at 8 B per cycle), the two add up to the time the channel has a task (a decode step's LM head: 3018 us = 1474 + 1530 +
14). `--gate CLASS` counts them in one class's segments only. Backpressure on one column does not stall the DDR port,
which serves the other columns in the meantime; the actual loss is a segment's time minus its bytes at the port's rate.
To split one stream's time exactly, count its port of the shim's switch: the port goes into `Event_Port_Selection_0`
(0x3FF00: MM2S0 and MM2S1 are slave ports 5 and 9, S2MM0 and S2MM1 master ports 4 and 5), and `PORT_RUNNING_0` (78) and
`PORT_STALLED_0` (79) then count the cycles that move 8 bytes and those that wait for the array.

Time the same thing on both sides of a comparison: `artlite-cli`'s "dispatches of N ms" measures `overlay.step`,
including the host's work inside it, while a `Transaction.durations` entry measures the dispatch alone (35B-A3B:
37.1 vs. 36.2 ms). In a script that steps an overlay itself, the first step of each variant (`ModelOverlay.keys`) also
builds its transaction: time its second use.

### Which counters to program

Core module (AM029 `Performance_Control0/1`):

| register | value | meaning |
|---|---|---|
| `0x31500` | `33 \| 34 << 8 \| 26 << 16 \| 26 << 24` | counter 0: cycles from event0 to event1 (INSTR_EVENT_0 = 33, INSTR_EVENT_1 = 34); counter 1: LOCK_STALL (26) cycles |
| `0x31504` | `1 \| 1 << 8 \| 33 << 16 \| 33 << 24` | counter 2: all cycles (TRUE = 1, the normalizer); counter 3: event0 occurrences, i.e., the number of windows |
| `0x31520 + 4 k` | | counter k's value |

- For memory stalls, use `23 | 23` (MEMORY_STALL) in counter 1.
- STREAM_STALL is 24 and CASCADE_STALL is 25.
- **A core's compute time with free memory** (what an operator would take if the DMA never kept it waiting) is ACTIVE
  (28) minus LOCK_STALL (26), memory stalls included; the busiest core sets the operator's floor. The two counters are
  read one at a time, so over a single dispatch their difference drifts by tens of us (a 12 us GEMM item read as
  12-37 us). Sample every 10 or more dispatches (`ARTLITE_PROFILE_SAMPLE_EVERY`); the result then repeats within ~1%.
  Measure in turbo.
- **Power mode**: during a dispatch, the counters count every cycle in every power mode: a core stalled 1 M cycles on
  a stream, a cascade or a lock counted 1.000-1.005 M. Between dispatches, clock gating (every mode but turbo) stops
  the array's clock (host register reads run it briefly), so a window or a stall that spans dispatch ends (a core
  waiting for the next dispatch) counts little more than its cycles inside dispatches: a 10 ms lock wait across
  dispatches counted a 0.02 M-cycle window in `default` and 18.5 M in turbo. Count such windows in turbo (`xrt-smi
  configure --pmode turbo` with no context open, `default` afterwards).
- A start == stop pair counts occurrences for pulse events and cycles for level events (stalls).

For compiled operators, use the profiling skill's `m:` counters, e.g.,
`ARTLITE_PROFILE_COUNTERS=33:34,23:23,m:77:77,m:79:79` (window cycles, memory stall, and conflicts on banks 0 and 2,
i.e., regions 0 and 1; this also works on a prefill GEMM's cores). Map buffers to regions with the core's
linker script (bank-conflicts.md, step 4).

The memory module of a core tile has 2 counters: control `0x11000` (start / stop bytes as above), values `0x11020` and
`0x11024`. `CONFLICT_DM_BANK_0 .. 7` are events 77 .. 84. The counts come in near-equal pairs, because banks 2i and
2i + 1 share 16 KB region i.

### Reading the numbers

- **Cycles per call** = counter 0 / counter 3. Compare this with the region's static cost (measure_ii's cycles
  including calls).
  - 20-30% above the static cost with memory stalls inside the window: bank conflicts or spills (SKILL.md section 3).
  - Equal: the schedule is accurate, and further gains must come from the schedule.
- **Lock stall** over the whole dispatch means waiting for data or for output space. When it dominates the GEMM cores,
  the stream (or the producer core) is pacing them.
- **A stall's share decides nothing by itself**: a placement that took the memory stalls of a Q8_0 expert gate / up from
  12% of its MAC cores' compute to 1% left its time as it was (the weights' stream binds). Time the item, with as many
  chunks a column as the model gives it: with 11 a column the columns' staggered start (`moe.expert_gemm`) hid most of
  what a placement of the NVFP4 gate / up gains (0.2 to 1.7%), with 16 and 32 even ones it was 4 to 5%, and in a prompt's
  chunk, whose columns are uneven, 2.8%.
- The stall counters (start == stop) cover the whole dispatch, not just the window, so they give per-window numbers
  only where the windows cover the dispatch (as in a harness). For a window over only some of a design's calls (e.g.,
  one format's tiles in an overlay), compare its cycles with the static cost, and compare the step time with the region
  ablated or doubled.
- **Share of the dispatch**: counter 0 / counter 2 per core. Sum the regions of one core type to find the unaccounted
  time (control code, waits).
- **A tile loop** (the decode overlays' main core): window a tile's period, from its command to the end of its epilogue
  (with the wait for the A object outside the window), per format and phase kind, and compare it against the DMA's time
  per tile (9280 B per column at 3.87 B / cycle: ~2400 cycles). Above that, the tiles are compute-bound even when both
  cores' kernels are below it (`restructurings.md` R9: the MoE frame's epilogue). A segment that runs over its bytes
  may be such a format: Qwen4's GDN GEMVs, Q5_K at 3268 cycles a tile, ran 53 us a layer over their bytes (its tables
  once per super-block pair: 2804 cycles, -20 us a layer). To get one format's share of the
  step, ablate its compute while keeping its page loads. Window a paged format inside its page entries, not in the
  resident dispatcher: an event in one of the dispatcher's cases breaks its switch table and grows the resident code
  past the room left by the pages. Compare its cycles with the GEMV harness's: if they exceed the harness's without
  any stalls to explain it, the shared code is picking up other formats' calls (aie-kernel-loops section 2, compile-time
  shapes).
- **Inside page code**: `--pc ROW:FUNCTION[,FUNCTION]` counts a core's cycles in up to two functions (PC_RANGE_0_1
  and PC_RANGE_2_3, events 20 / 21, over `npu_regs.PC_EVENTS`), beside its lock stalls and all its cycles. With every
  other format's page entries emptied, a range can cover a single format's paged functions. By hand, PC_RANGE_0_1
  combined through COMBO_EVENT_0 (event 9: Combo_event_inputs 0x34400, control 0x34404, 0 = A and B) with MEMORY_STALL
  counts the memory stalls in a range.
- **Calls of a function** (in an overlay, whose loops run whatever the commands say): `--calls ROW:F1[,F2,F3,F4]` sets
  PC_Event0..3 to four functions' entries and counts `EVENT_PC` (16 .. 19) with start == stop counters: calls per step
  for four functions per core per pass. The counts follow the call structure (one call of each of a tile's kernels per
  command). Multiplying call counts by measure_ii's cycle estimates does not match an overlay core's busy time: its
  kernels' trip counts come from arguments and its dispatchers' branches from data, which no static path knows (36%
  off on a Qwen 9B decode step, every block of a branch counted).
- Example: `restructurings.md` R1 (570 -> 437 cycles per unit; memory stall 7.25 -> 0.24 ms per core and chunk).

### Attributing a core's counts

PC ranges and PC events count where the core's PC is, which is not always the instruction that waits:

- **A stalled lock acquire counts its cycles after the next lock operation** (or after a jump's delay slots), not at
  its own bundle. A range that ends at an acquire misses its stall, and the next range takes it: waits blamed on a
  command slot's and a result's acquire were the X object's acquire before them. End a range at the next lock
  operation, and read a stall as the wait of the acquire before it.
- **Pages share their slot's addresses**: a range inside a code page counts whichever page is loaded (a helper's
  `pgr_hcu` range measured the Q6_K GEMV). `artlite.timeline` refuses a function whose range other pages of the core
  also hold code in; empty their entries, or count a range past their code.
- **PC_Event registers hold the address's bits 13:0**: a range ending at 0x4000 wraps to 0 and counts nothing. The tool
  writes the last byte's address (end - 1); by hand, end it at 0x3ff0.
- **The addresses must be the build's**: another build's addresses (a 4-slot design's on the 8-slot one) count other
  code without any error. The tool resolves names from the ELFs and code pages of the design that dispatches the
  transaction.

## Reading core L1 from the host

`read_aie_reg(col, row, addr)` also reads data memory. The tile address is the core's address minus 0x70000: a
workspace at core address 0x71000 (see the core's linker script, `cores/<program>.ld`) is at tile address 0x1000. Use it
to read state words or debug values that the kernel stored after a dispatch. Each call reads one word, so keep it to a
few words.

## The core's timer in a kernel

`get_cycles()` (aie_api's `aie::tile::current().cycles()`) reads the tile's 64-bit timer (Timer_Low / Timer_High) in a
single `mov r1:r0, cntr`, with no setup in the runtime sequence (used by `probe.py`'s clock probe and GemmQ's pacing).
A `read_tm` of Timer_Low (0x340F8) stalls the core unless the runtime sequence has enabled its processor bus (bit 0 of
0x32038).

## What does not work

- Memtile counters: see the profiling skill's KMD limits (reading registers ≥ 0x91030 hangs the context).
- Each core tile has only 4 core counters and 2 memory-module counters: measure more events over several dispatches.

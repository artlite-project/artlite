---
name: profiling
description: NPU-side profiling of Artlite — hardware performance counters around kernel event0()/event1() markers in RTC operators, dumped to Chromium JSON (Perfetto), and the overlays' dispatch timeline (artlite.timeline). Use when measuring on-tile cycles of AIE kernels, DMA stalls, or where an overlay step's time goes.
---

# NPU Profiling in Artlite

Two tools: counters for RTC operators (environment variables, dumped as **Chromium JSON**, which you can load in
https://ui.perfetto.dev or `perfetto`, or grep), and the timeline for the overlays' dispatches.

Fused operators and libraries (`operators/fused/`) and the overlays (host-built transactions with no design runtime
sequence) bypass the counter hook. An overlay's dispatches are profiled by `python -m artlite.timeline -- COMMAND`: the
firmware's timeline per phase with each phase's bytes, the cores' stalls, PC ranges and calls by function name, the
shims' channel stalls. A library's items are counted by hand, one item per dispatch. Both, and the rules for
attributing the counts (stalled acquires, code pages, the build's addresses): aie-kernel-perf-optimization
`reference/measuring.md` "Per-core event windows and counters".

## event0()/event1() cycle counters

Kernels emit pulses on the core events `INSTR_EVENT_0` (0x21 = 33) / `INSTR_EVENT_1` (0x22 = 34) through the
`event0()` / `event1()` intrinsics. The build puts register writes in front of the operator's runtime sequence
(`profiling.inject_perf_counters`) that program each core tile's 4 performance counters (`Performance_Control0/1` at
0x31500/0x31504, values at 0x31520..0x3152C). After every sampled dispatch the C++ runtime
(`artlite._native.Profiler`) reads the counters through the context-scoped `AMDXDNA_AIE_TILE_READ` ioctl and appends
Chromium "C" counter events to `$ARTLITE_PROFILE_DIR/<OpClass>_<key>_counters.json`. The ioctl needs no root, but only
xdna-driver's module provides it: with Linux's in-tree driver and with the XRT backend, counters raise
`NotImplementedError`.

Values are **per-dispatch deltas** of cumulative counters. For example, the sum of all `event0→event1` window cycles
since the previous sample, divided by the event0 count, gives the average kernel-call cycles within the window.

The same file has a `host` process with three tracks per sampled dispatch: `dispatch wall us`, `device busy us` (the
driver's fdinfo busy time from mailbox send to response; wall - busy is the host's submit and wake-up time; Linux's
in-tree driver reports no busy time, so this track reads 0 there) and `H clock MHz` (as reported by the driver).

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ARTLITE_PROFILE` | unset | `1`/`counters`; unset/`0`/`off` disables profiling (zero cost, no hook installed) |
| `ARTLITE_PROFILE_DIR` | `./artlite_profile` | output directory |
| `ARTLITE_PROFILE_COUNTERS` | `33:34,34:33,33:33,34:34` | perf-counter `start:stop` pairs. Core module: max 4. The prefix `m:` selects the core tile's **memory module** (max 2) for DM bank conflicts / DMA events, `mt:` the **memory tile** (row 1, max 4), and `sh:` the **shim/PL tile** (row 0, max 2); each class dumps to a separate file (`_mt_counters.json` / `_sh_counters.json`). Event **names** (`artlite.npu_events`) are accepted. Fewer pairs mean less readback overhead |
| `ARTLITE_PROFILE_SAMPLE_EVERY` | `1` | sample counters every Nth dispatch; the deltas cover the N preceding dispatches |

Counter limits come from aie-codegen's AIE2P map (mlir-aie's
`third_party/aie-codegen/aie-regdb/globalparams/xaie2pgbl_params.h`): memtiles have 4 counters and shims 2 (AM029's
6 are Versal's).
- **Reading an address that is not a register hangs the KMD context permanently** (ETIME, then ENODEV; the NPU needs a
  driver reload or a reboot). Reading memtile counters at ≥ 0x91030 did this, and so did reading core 0x38004 (AM029's
  Core_Status; AIE2P's is at 0x32004), after which the driver reload failed to start the NPU (SMU) and only a reboot
  helped. Look an address up in the AIE2P map before reading it.
- Memtile per-task START->FINISHED window pairs count 0; use GROUP_DMA_ACTIVITY dwell and stall levels instead.

## Performance overhead (measured on Strix Point, NPU2)

Per sampled dispatch:

```
cost ≈ 20 us x num_core_tiles x num_counter_pairs   (one firmware round trip per read; serialized,
                                                     multi-threading does NOT help)
```

Measured on a 32-core bf16 x bfp16 GEMM (2048x512x1024), per-dispatch median:

| config | dispatch time | overhead |
|---|---|---|
| profiling off | 274 us | — |
| counters, 4 pairs, every dispatch | 2925 us | +2.65 ms |
| counters, 2 pairs (`33:34,34:33`), every dispatch | 1560 us | +1.29 ms |
| counters, 1 pair (`33:34`), every dispatch | 941 us | +0.67 ms |
| counters, 4 pairs, `SAMPLE_EVERY=10` | 268 us (unsampled) | spikes when sampled |

- The injected write32 preamble itself is **negligible** (268 vs. 274 us when sampling every 10th dispatch): counter
  configuration does not slow the NPU side.
- The same GEMM at 4096x4096x2048 (DMA-bound, ~24.5 TFLOPS unprofiled) drops to 13 TFLOPS with 4 pairs every
  dispatch and to a 22 TFLOPS mean with 4 pairs at SAMPLE_EVERY=5; **2 pairs at SAMPLE_EVERY=10 reach 23.1 TFLOPS
  (within 6%)**.
- For small, µs-scale operators, always set `ARTLITE_PROFILE_SAMPLE_EVERY` ≥ the op count, or the readback dominates.
- **Observer effect**: the readback (~20 us x tiles x pairs) happens between dispatches, so in turbo it shows up in
  the inter-window (34:33) counter and in LOCK_STALL totals. For idle / stall attribution, aggregate over the whole loop
  (`SAMPLE_EVERY = loop length`) or subtract the readback before calling the remainder "overhead" or "waiting for
  data". Window-internal metrics (busy cycles, counts, vector instructions) are unaffected.

## Usage example

```bash
source .venv/bin/activate  # in the repo root

# Counter profile a kernel (event0/event1 windows), ~95% less overhead than
# per-dispatch sampling:
ARTLITE_PROFILE=1 ARTLITE_PROFILE_COUNTERS=33:34,34:33 ARTLITE_PROFILE_SAMPLE_EVERY=10 \
  python -c "import numpy as np; from ml_dtypes import bfloat16; from tests.operators.elementwise import GeluOperator; \
             op = GeluOperator(size=65536, tile_size=1024).compile(); \
             [op.run(np.zeros(65536, bfloat16)) for _ in range(100)]"
```

Kernel side: put `event0();` / `event1();` around the code of interest. The GELU / SiLU harnesses in
`tests/operators/elementwise.py` already have them, and operators put them behind switches (the prefill attention
under `ablate=("ev_...",)`, the vision and DiT cores under `win=`). In an operator with several kernel calls per step, put
`event0()` at the start of one kernel and `event1()` at the end of another to time the whole step (GemmQ:
`GemmQOperator(ablate=("ev_kt",))`, also `"ev_dq"` / `"ev_mm"`); the per-window average is then 33:34 / 33:33.
Counter labels in the JSON come from `artlite.npu_events` names for known ids.

## Interpreting the output

### Counter semantics (AIE2P, from aie-codegen's xaie_perfcnt + measurements)

- `start != stop`: the counter accumulates **cycles between the start and stop events** (e.g. 33:34 = cycles inside
  the event0()→event1() markers, accumulated over all windows in the dispatch).
- `start == stop` on a PULSE event (INSTR_EVENT_0/1, INSTR_LOCK_ACQUIRE_REQ, INSTR_VECTOR...): the counter counts
  **occurrences**.
- `start == stop` on a LEVEL event (LOCK_STALL, STREAM_STALL, MEMORY_STALL, CASCADE_STALL): the counter counts **cycles
  while the level is high** (e.g. 26:26; on a GEMM, the LOCK_STALL dwell ≈ 100% of the measured inter-window idle
  time, and STREAM_STALL = 0).
- The readout is a 32-bit modulo delta vs. the previous sample. Each JSON row is one dispatch window with args =
  `{"value": <delta>}` (a single key, so that Perfetto renders exactly one track per counter label per tile).
  In turbo the counters keep counting between dispatches, so the idle counter captures host gaps; with clock gating
  on (every other power mode) the array's clock stops between dispatches and they barely count there.
- In Perfetto, each tile shows as a process (`tile(c,r)`) and each counter as a track (e.g.
  `INSTR_EVENT_0->INSTR_EVENT_1 cycles`).
- Column indices in the counter output are design-absolute; the runtime translates them through the context's
  `partition_start_col()`.

### Event catalog

The events worth counting, per module (core, memory, shim, memory tile), with their ids: `reference/events.md`.

## Files

- `src/artlite/profiling.py` — the configuration (`ProfileConfig.from_env`, parsed once per process, so set the
  environment before the first compile; a malformed variable raises an error that names it) and the counter writes.
- `src/artlite/npu_regs.py` — the performance-counter registers of the four tile modules (core, memory, memtile, shim)
  and their control words; a design that programs counters itself (`window_counter_writes`) takes them from there.
- `src/artlite/npu_events.py` — the event names and ids of the four modules.
- `csrc/artlite/profiler.{h,cpp}` — `artlite::Profiler` (context-scoped counter reads + Chromium JSON writer).
- `csrc/shim_xdna/hwctx.{h,cpp}` — `hw_ctx::read_aie_reg` (`AMDXDNA_AIE_TILE_READ`) and `partition_start_col` (the
  device-wide READ/WRITE_AIE_REG ioctls return EOPNOTSUPP, and SET_STATE is root-only).
- `src/artlite/operators/build.py` — compile-time integration; the cache key includes the counters.
- `src/artlite/timeline.py` — the overlays' timeline.
- Tests: `tests/test_profiling.py`.

Reference docs: AM027 §"Profiling (Performance Counters)", AM029 CORE_MODULE `Performance_Control0..2` /
`Performance_Counter0..3`.

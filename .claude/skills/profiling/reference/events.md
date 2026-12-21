# Event catalog (aie2p / NPU2)

Get the full list (402 events) from `aie.utils.trace.events.get_events_for_device("npu2p")`, in the classes
CoreEvent, MemEvent, ShimTileEvent and MemTileEvent. Only a fraction are useful day to day:

**CoreEvent (core tile, core module)** — what runs on the core:
| id | name | note |
|---|---|---|
| 33 / 34 | INSTR_EVENT_0/1 | kernel markers, `event0()`/`event1()` |
| 35 / 36 | INSTR_CALL / INSTR_RETURN | function call/return |
| 37 | INSTR_VECTOR | vector instruction count (0.57/cycle inside GEMM windows) |
| 38 / 39 | INSTR_LOAD / INSTR_STORE | LSU activity |
| 23 | MEMORY_STALL | core waits on data-memory bank conflict arbitration (aggregate) |
| 24 | STREAM_STALL | a core stream get/put has no data / no room |
| 26 | LOCK_STALL | core waits on a lock (ObjectFifo acquire) |
| 25 | CASCADE_STALL | the cascade (tile-to-tile accumulator) has no data |
| 44 / 45 | LOCK_ACQUIRE/RELEASE_REQ | occurrence counts |
| 28 / 29 | ACTIVE / DISABLED | core state dwell |
| 40 / 41 / 42 / 43 | INSTR_STREAM/CASCADE_GET/PUT | instruction activity per class |
| 74-105 | PORT_IDLE/RUNNING/STALLED/TLAST_0..7 | per stream-switch port; needs the port-select register mapping (trace mode emits it automatically through PortEvent) |
| 107-122 | BROADCAST_0..15 | broadcast channels (the trace start / stop sync uses 14/15) |
| 124-127 | USER_EVENT_0..3 | user events |

**MemEvent (core tile MEMORY module; only 2 counters)** — the tile's local 64 KB DM plus its DMAs and locks:
| id | name | use for |
|---|---|---|
| 77-84 | CONFLICT_DM_BANK_0..7 | **per-bank conflict counts**, the metric for DM bank placement. The heavy hitters show which bank your buffers fight over (a GEMM whose stack, A FIFOs and A staging shared banks 0-1: ≈ 8.4M conflicts over 23 runs there vs. 0 on banks 2 and 3) |
| 19-30 | DMA_*_START/FINISHED_TASK/BD | DMA channel task rates (4 channels = 2x S2MM + 2x MM2S) |
| 31-34 | DMA_*_STALLED_LOCK | DMA waits on locks (FIFO underrun) |
| 35-38 | DMA_S2MM_*_STREAM_STARVATION / MM2S_*_STREAM_BACKPRESSURE | stream handshakes inside the tile |
| 39-42 | DMA_S2MM_*_MEMORY_BACKPRESSURE / MM2S_*_MEMORY_STARVATION | memory ports |
| 44-75 | LOCK_SELx_ACQ_EQ / _ACQ_GE / _REL / _EQUAL_TO_VALUE | per-lock transitions (the lock is selected through the lock-select registers) |
| 16/17 | WATCHPOINT_0/1 | address watchpoints (debug) |

**ShimTileEvent** (per column): DMA S2MM_0/1 + MM2S_0 start/finish/stall/starvation (14-37), i.e. the DDR-facing DMAs.
`DMA_mm2s_START_TASK→FINISHED_TASK` pairs measure fill latency from host DDR.

**MemTileEvent** (row 1): the same DMA family SEL0/1 (21-44), **CONFLICT_DM_BANK_0..15** (the memtile has 16 banks),
and PORT_*; this is where B fan-out and C-join conflicts show up.

UG1076 sections worth reading: "Memory Stall Analysis" (bank arbitration is round-robin; a conflict means 2+ accesses
to the same bank in the same cycle), "DMA Stall Analysis" (a table of lock-starved DMA patterns), "Stream Stall
Analysis", and the "Metric Sets" tables (functions / partial_stalls / all_stalls / s2mm_channels etc.). AM029 has the
register layouts; AM027 describes the event-logic architecture.

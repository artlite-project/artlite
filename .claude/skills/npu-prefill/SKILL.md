---
name: npu-prefill
description: Build, extend or speed up a model's prompt prefill on the NPU on top of its decode overlay (GemmQ / GemmQd, chunk programs, caches, accuracy gates). Use when porting a prefill (also MoE or drafter), changing its operators or chunk program, or chasing its speed or accuracy.
---

# Prefill on the decode image

Reference implementations: `models/qwen35/prefill.py` (`QwenPrefill`), `models/gemma4/prefill.py` (`GemmaPrefill`) and
`models/llama/prefill.py` (`LlamaPrefill`: pre-norm residual adds, one column per KV head, and the shared attention on
the decode's KV record format in `prefill/attn/`); their module docstrings describe each layer's operators. Read the
one closest to the new model first, then `prefill/gemm.py` (the GEMM planner they use), `prefill/norm/` (the residual
norms: bf16 `PrefillNormOperator`, fp32 `ResidualNormOperator`) and `prefill/chunks.py` (`ChunkPrefill`, their base
class, which handles the chunk plan, pieces, buffer slices and library program; a model supplies its runlist, static
buffers and time model). For kernel loops inside a prefill, use the **aie-kernel-loops** skill; for its speed and data
movement, **aie-kernel-perf-optimization**.

## The shape of a prefill

- **One device, no copies.** The prefill's buffers (the fp32 residual, bfp16 panels, GEMM outputs, per-layer inputs)
  and the overlay's buffers (weight image, KV caches, recurrent states) live on the overlay's device, and the chunk's
  program addresses slices of them. Weights are read in place, never from a second, expanded copy.
- **GEMMs**: `prefill.gemm.plan_phase(image, region, T, ...)` turns a region of the decode image into GemmQ / GemmQd
  operators with their weight offsets; `ops=` (a dict shared across layers) turns identical GEMMs into one object, and
  so one design in the ELF. Options: `act` (the gate/up epilogue: silu / gelu), `k_part` (runs a long-K projection in
  K parts, with the A strip resident in the memtile, fewer C-tile roundings, and the parts summed by the consumer's
  residual add), and `pitch` (the output column pitch: `phase_pitch` / `d_pitch`). Keep a model's options in one helper
  (`gemma4.prefill.plan_gemm`) that the prefill, its tests and the experiment scripts all call.
- **Chunk program: layer-major over sub-chunks.** A chunk of T tokens runs as S = T / SUB sub-chunks. Each operator of
  a layer runs over the sub-chunks back to back, so consecutive items of one operator object share one ConfigureOp;
  the flash attention runs once over the whole chunk. SUB is the GEMMs' whole MAC tile (for GemmQd, mac_rows x m, e.g.
  3 x 96 = 288). Chunk sizes are multiples of SUB, so a prompt just above a multiple pays for a whole extra sub-chunk.
- **Short prompts get dedicated sizes.** A chat prompt in a SUB-token chunk pays every operator's ConfigureOp and
  passes for tokens it does not have. Sizes below SUB with operators planned at that T (`ChunkPrefill.SMALL`: one
  sub-chunk; 64 / 128 for Llama and Qwen) took Llama 3B's 26-token prompt from 183 to 133 ms, and the Qwen 9B's / 27B's
  32-token prompt from ~222 / ~650 to 159 / 452 ms (the weights still stream once, which costs ~0.6 of a sub-chunk's
  time at 64). Plan their input projections at SUB's pitch where buffers outlive a chunk in that layout (Qwen's conv
  states). Choose their operators by speed, not by configuration size (configurations go by control packets for GemmQ,
  the attention on 4 rows and the norms on 4 columns, also in qwen35; 3B's chat prompt drops from 96 to 70 ms). Long
  prompts go the other way: chunks past 2048 tokens built from whole 1024-token sub-chunks (Llama 3072 / 4096, where
  the flash attention's 64 passes allow it) halve the ConfigureOps per token (1B 8K TTFT 1.29 -> 1.21 s). Beyond the
  flash attention's 64 passes, a chunk's attention runs as items of 2048 tokens, each at its own positions
  (`AttnOperator(part=)`, with separate scratchpad parameters per item; the preps write the whole chunk's records
  first). This lets an MoE model's experts stream their weights once per chunk, which is weight-bound below ~4096
  tokens (Flint's 8192-token chunks: TTFT 8K 5.4 -> 3.8 s, 32K 31.8 -> 23.6 s, with the attention's planes below).
- **Library ELF** (`fused.Library`): each design is compiled once, whatever the depth and chunk sizes.
  `run(items, splits=, bufs=, hooks=)` assembles a chunk's program on the host and dispatches it in pieces of whole
  layers, each estimated to stay under `PIECE_BUDGET_S` (the driver kills a dispatch after 2 s, and DDR contention adds
  up to 40%), or under `PEER_PIECE_S` while another process uses the NPU (its requests wait for a piece to finish).
  Keep a per-layer time estimate (`layer_seconds`) for the splits and the chunk planner, fitted to measured chunks
  (sizes x positions; Llama's is within ~5%): a model that is off by 2x puts a 48-token prompt in a 256-token chunk
  (58 ms) instead of a 128-token one (44 ms). Terms that scale with the model's dimensions should fit one set of
  constants to all its sizes (for Qwen: weight bytes, GEMM items, hidden size, v heads and q heads, plus the flash
  attention per cached position as the larger of its cache bytes and its cores' cycles; this fits the 1B, 9B and 27B
  within ~2%); constants fitted to the largest model alone were 2-3.7x too high for the 1B. A program's ConfigureOps
  alternate between two PDI-load slots, so each program has pieces of two parities, assembled on the host (~1 ms a
  piece). `run` assembles the next piece behind the one running and, as a run ends, what it can of the next run's (the
  other parity); the rest waits for the first runs (Qwen4's 1024-token chunk: +0.14 s, then +0.08 s), so
  `ChunkPrefill.prepare` assembles a prompt's chunks from both parities before it is timed (`Library.assemble`, with
  the hooks' items as cuts: a model whose hooks start pieces lists them in `hook_points`), up to the chunk whose
  pieces the library no longer keeps (`PIECES_KEPT`; a 295K-token Qwen4 prompt's 102 chunks are 3 GB of pieces).
- **Runtime values** (position, cache offsets, window starts) are scratchpad parameters set per chunk (`params()`).
  They exist only for operators in the library (an unknown name raises) and are range-checked against the arguments'
  declared sizes (declare the cache argument with padding past its end). One parameter name has one value per program,
  so two variants of an operator that need different values cannot share a program. A parameter's range is the
  tightest among all operators in the library that read it, in any program, so one name for every size needs every
  reader's argument padded by the largest size less the smallest (the attentions', the preps' and QSA's pooled keys':
  `kv_pad`, `ChunkPrefill.SHARED_KV_RANGE`, the overlay's `KV_PAD`); a variant with a smaller argument otherwise gets
  a separate name or, where its value is fixed, no parameter at all. A missed reader fails only where the plan puts a
  small chunk near the caches' end: the slice tests call `tests.common.check_param_ranges` (every size's values at
  every start the planner allows, against the library's `params.txt`).
  A library's runtime sequence reads at most 32 parameters (aiecc refuses more), so names per size run out fast
  (Qwen4's 11 sizes reached 80): pad instead, and give per-size data a pitch that does not depend on the size (QSA's
  masks at 4096 tokens a window, so a window's offset is one parameter).
- **No design depends on the capacity** (`-c`): an argument read at runtime positions (a cache, QSA's keys and masks)
  is declared for the model's context (`ArgSpec(bound=True)`, `chunks.positions_bound`), its pitches and counts are
  fixed or parameters, and the buffers behind it are sized for the capacity (`_own_sizes`), so one library serves every
  `-c` up to the context (`Library.items` checks no bound argument's size). Work whose count grows with the position
  past what a BD's iteration counts (64) is a repeat region (`fused.repeat`: QSA's bands of 64 full windows), which
  each program puts as many times as its chunk needs (`Library.items(repeats=)`, the key's copies: `_repeats`): a
  design per count made Qwen4's library grow with the capacity (108 MB of MLIR at 40K positions, 184 MB at 1M).
- **A device per chunk size only where the data movement differs**: an operator whose design depends on T only through
  its cores' loop counts reads them from `CHUNK_T` (`prefill.chunks`: the program's T, which the model's `params` sets;
  the operator declares it in `item_params`, and `ChunkPrefill._reads_chunk_t` checks that every item reads it as its
  chunk's T, never a sub-chunk's): `t_param` on the attention, QSA, GDN scan and combine operators, `mc_param` /
  `mc_unit` on GEMMs (`ceildiv_i32` for a unit below the MAC step, `div_i32` for powers of two). An operator of a
  sub-chunk reads `SUB_T` instead (the sub-chunk's t: the norms, the HC operators, GDN's prep and out, AttnPrep,
  Engram, DFlashPrep; `ChunkPrefill.chunk_params` sets both). Its sizes then share one device while each keeps its own
  runtime sequence (BDs, lengths, addresses), and the outputs stay bit-identical. A parameter is not free: mlir-aie
  syncs each one a core reads in every RunOp (a write, the firmware's `update_from_scratchpad` at ~0.17 µs and a lock
  release: +5-10 µs an item for the HC, GDN and norm operators at 256 tokens), which `Library` turns into a write32 of
  the value (`bdelide.host_params`). Where BD counts or memtile walks change with T (a `repeatCount`, a pool size),
  give the sizes separate T-groups, not a parameter. A device per T took Qwen4 + DFlash2's library to 418 devices
  (121 MB of MLIR, a 312 s cold build) against 126 (79 MB, 127 s) at the same speed.
- **Long runtime-sequence loops are periodic regions** (`fused.repeat.periodic`; `periodic=True` where a library builds
  the operator): aiecc lowers the loop's head, two periods and its tail, and the library's cut writes out the copies
  between (`repeat.unroll`: copy j = copy 0 + j times the difference of copies 1 and 0, in the words and the BDs'
  offsets), so the RunOps the NPU runs stay word for word. The attention's pass loop and the GEMMs' token-chunk loops
  (one region per pass with `w_res`) took Qwen4 + DFlash2's library from 79 to 36 MB of MLIR and its cold build from
  77 to 45 s. The head must hold the iterations in which aiecc's queue model of the RunOp is not yet steady: the model
  carries the unawaited pushes of the library's earlier entries (the GEMMs' A and B fills are never awaited), so its
  queue-room polls and held BD ids settle after a number of iterations that depends on the entries before, not on the
  operator's form. The attention settles after `PASSES_IN_FLIGHT` passes; a GEMM head of 2 was enough in Qwen4's
  library but not in 12 other apps' (the same form passed in one library and failed in another), 3 still not in four,
  4 in all. The cut asserts that the two copies are one period apart, so a head too short fails at the library's
  load, never on the NPU: check a new head or loop with `tests/txn_dump.py --libraries` over every library app.
- **Caches in the decode's layout**: a prep operator writes the chunk's K / V records where the decode would, and the
  flash attention reads the chunk's history from the same cache, so the decode continues with no host work. Linear
  caches (also used for sliding windows, after a guard of one window) keep the window reads at one BD per pass.
  Recurrent states (GDN) work the same way: they are read and written in place, in the decode's format.
- **Layers that share caches** (Gemma E4B's layers 24 .. 41) do no work for the prompt's tokens except the last one: the
  prefill stops at the last layer with its own cache, and that layer only writes its cache.
- **Inside a chunk.** A `HALTS` prefill's chunk stops at a host step (`Library.run`'s hooks) when its caller's `halt`
  raises (the states past a checkpoint are then unknown, and the overlay's device stale), and `save_at` positions get
  their checkpoints from host steps (`can_save`; Inkling's `_save_rows`): the caches' records before a position are
  what a chunk ending there writes, so only the recurrent state is copied, from the buffers that still hold its rows.
  Copy in a step that runs beside a piece that writes none of them (a hook outside `synced`: Inkling's MoE's second,
  while the gathered norm runs): in a synced step the NPU waits for the copies. A recurrent model whose turns go back
  to a position before the cached end picks it by estimate (`NpuModel.resume_seconds`: chunks by `valid_seconds`,
  steps by `step_seconds`).
- **The prompt's last token** needs logits: Qwen runs the LM head on the last row of x (`QwenOverlay.logits_of`);
  Gemma finishes the token with an overlay step starting from the prefill's last layer (`GemmaOverlay.step(start=)`,
  with x set to the chunk's residual at that layer's input: `GemmaPrefill.residual`), so only the layers that the
  prefill skipped stream their weights. For Inkling the host writes the chunk's last row of the states that the
  output mixes into the decode's state array, with the mix's partial sums, and runs the LM head's phase alone
  (`InklingOverlay.logits_of`).
- **Readout models** (embedding, rerank, decision files) pack several inputs into a chunk and some run non-causally:
  read `reference/readouts.md` before touching `pack`, `causal=False` or `NpuModel.readouts`.
- **App** (`models.overlay_model.OverlayModel.prompt` / `forward`): decode steps run up to the next position where a
  chunk can start (whole cache groups), then the planner's chunks, then decode steps after them. Each chunk's inputs
  (embeddings, per-layer token rows) are prepared on a worker thread while the previous chunk runs. Gemma's first chunk
  starts with its embeddings and receives inputs that later operators read through a `Library.run` hook
  (`GemmaPrefill.run(e=Future)`). A cancel can stop a chunk of seconds (`ChunkPrefill.HALTS`), at its synced hooks only:
  an unsynced hook runs while the piece before it does. The states past the last checkpoint are then half run, so the
  sequence goes back to it.

## Gates (test each before building on it)

1. **GEMMs alone** on the real image at the sub-chunk size: check the output against the host model
   (`tests/prefill/test_gemm.py`), the time and TMAC/s per phase, and the plans (passes, tiles, m, A resident). For new
   tile shapes, check the DMA layout first, on the host (`tests/gemm/test_dma.py`: add cases with the model's tile
   geometry).
2. **Each other operator** against an fp64 model at the kernel's rounding points: norms within ~2^-16 for the fp32
   residual, and within 1.1x the error of the exact values rounded to the output format (bfp16 panels); the attention
   within 1.1x the bfp16 rounding of the exact attention computed on the cores' actual operands (their Q panels, the
   cache they read). Test edge positions: p0 = 0, a window start, the guard, and chunks after a history.
3. **Layers in a program**: compare the caches that a few layers leave against the decode path's (slow test).
4. **The model**: run a prompt through the prefill vs. the same prompt as decode steps. Check the caches at the last
   layer with its own cache (within a few % rms, K and V separately), KL(same) of the text after it against the fp32
   reference (Gemma: <= ~0.0005), argmax agreement, and `forward`'s last-token logits vs. a whole decode step's. Once
   the numbers are known, tighten the asserts to just above them.
5. **The drafter**, for a model that has one: compare its teacher-forced drafts after a fixed prompt set through the
   prefill vs. as decode steps (`tests/common.py` `draft_gate` over its `forced_drafts`: for each position
   of the model's greedy replies, the tokens a round would give, whether the first guess equals the model's argmax, and
   its probability). The drafter reads what the prefill wrote (Qwen: the drafter's own records of the prompt's rows,
   built from the prefill's hidden states and the host's carry after decode steps; Gemma: the caches of the last layers
   with their own caches), which the model's KL does not see. On the 35B-A3B, records whose h had 20% rms noise cost 2%
   of the tokens per round, and records without h cost 25%, at a model KL of 0. Tokens per round react first (through
   the later guesses of a round); give every prefill path that the drafter reads a prompt in the set. After a change of
   the caches' record format, run one load and one prompt with the drafter before anything else: its caches can keep
   another format and group size than the model's (Inkling 2: hi + lo K beside single planes), so its preps write at
   offsets of their own (`PrepOperator(kv_params=)`).
6. **The app** against the previous commit, run from a worktree in alternated processes (aie-kernel-perf-optimization
   `reference/measuring.md` "Comparing against another commit"), with a ~1K and an ~8K prompt (the essay corpus).

## Accuracy

- Gemma's rules: keep the residual in fp32, scales of a whole vector (1 / rms) as bf16 hi + lo, Q, K and P as bfp16
  hi + lo panels in the attention (a single bfp16 P doubled the cache error), and V and the GEMM inputs as single
  bfp16. Llama meets its gates with less: a bf16 residual (`PrefillNormOperator`, which sums the deltas in fp32 and
  rounds once, halving the norms' bytes) and single bfp16 Q, K and P panels. Per-dim q / k norm weights (Qwen3's reach
  ~100, putting a block's dims ~1e5 apart) need hi + lo Q and K (`prefill.attn.Shape.qp`, `kv_k` hilo: Qwen3 0.6B's
  chat KL 0.0053 -> 0.0037). The readout models (embedding, rerank and decision files: `models.readouts.readout_model`)
  also use hi + lo P (the prefills' `precise`): their prompts are short, so it costs only ~1% of the attention; a chat
  model's long prompts keep single P (its cores are the bound there: +20% at 8K).
- The GEMMs' accuracy floor is their 8-bit operands: weights dequantized into bfp16 blocks (Q8_0's bf16(d) q needs ~15
  bits) and bfp16 activations give ~0.15% of a row after 28 layers (a CPU model with those roundings matches the NPU's
  error); llama.cpp's CPU and Vulkan builds differ by ~0.05%. Embeddings and decision probabilities show it; tokens
  rarely do.
- Evaluate a precision change on KL means over several sequences (Llama: three chat prompts and three essay windows),
  since one or two prompts move by ~30% with small rounding changes. With a drafter, also check its gate (Gate 5): a
  prompt's tokens per round move by up to ~2% between equivalent paths, and the set's mean by up to ~0.6%.
- Measure a control beside it: the same build with half of the embeddings' values moved by their last bit. On Inkling 2
  (MoE) that alone gives KL 0.0051 over 32 texts of 1024 tokens, and a format change at that level cannot be told from
  rounding. Check that the control's output differs (a text split into two chunks can give the same bits), and take more
  than two long texts: two give no standard error.
- An MoE model is chaotic: any rounding change flips a near-tied expert (on Qwen3.6-35B-A3B, llama.cpp's own prompt
  and one-token graphs pick a different top 8 for 40-70% of the tokens by the last layers), and a 1e-7 change in the
  router's logits already reaches llama.cpp's prompt-vs-decode KL. So KL cannot rank its formats. Rank them instead by
  their error in one block on llama.cpp's inputs (against llama.cpp's own Q8_K error there) and by the paired
  next-token NLL on an 8K essay window over two trajectories (prompt graphs of two ubatch sizes: ~1e-2 nats of noise
  per run). Its router uses BFP16 hi + lo rows against x hi + lo, with fp32 logits up to the top k (single BFP16 rows
  change 6% of the top-8 sets per layer and cost ~2.5e-2 nats per token; bf16 logits change 11%).
- The attention's planes for an MoE model: decide K (the decode's caches too) on teacher-forced decode steps over
  several short texts (paired NLL, KL against llama.cpp), not on long prompts, whose routing chaos (~1e-2 nats over
  512 tokens) hides the effect. Flint's single K was within the noise after 32K-token prompts but worse on all six
  512-token essays (+0.013 nats per token); its single Q and P showed no difference (q / k norm weights up to 7.5) and
  made the full attention 1.2x slower at 30K.
- Long-K output projections in K parts (`plan_phase(k_part=)`): each part's bf16 C tile sums fewer k-tiles, and the
  residual add sums the parts in fp32. Splitting Llama 3B's down projection (K 8192, 128 k-tiles) into two parts cuts
  KL(same) on a chat prompt from 0.00071 to 0.00031, and on an essay from 0.00122 to 0.00101.
- Rank fixes by simulating the rounding points on the CPU before writing kernels, averaged over several prompts
  (aie-kernel-perf-optimization `reference/numerics.md` "Precision studies", and its model-level rules: a GemmQd
  prefill's remaining error sources contribute about equally).

## Speed: where a chunk's time goes

- Per piece of a real chunk: `Library` keeps each piece's shortest duration (`_cache._ends`, keyed by the items list
  and the piece's bounds), so run a prompt, then map the pieces to their items' operators. Per operator: run its items
  of one layer alone through `lib.run`, on the buffers a chunk left behind (~0.2 ms of dispatch each).
- Per operator kind: drop its items from the program and time the rest.
- Per design switch: time a program in which one item of the design alternates with another kind's item, minus both
  repeated alone (with no switch between them); or time the program's configurations alone (with its RunOps dropped).
  Each switch costs ~30-40 µs: ~0.06 µs per transaction operation, 0.13 per maskwrite (stream switch ports, the
  loader's route, the shim, the previous design's cores held in reset, the core enables; less the writes of values the
  previous design left: `fused.trim`), plus program and data memory, BDs and locks written by control packets
  (`fused.ctrlpkt`, each tile quiesced first); the PDI load's array reset (37 µs) happens only at a piece's first
  configuration (`fused.program.Quiet`). A layer of a dozen operators spends ~0.4 ms on switches whatever the chunk
  size (d3-lite's 64-token chunk: 7.1 of 23.5 ms; Qwen3 0.6B's: 6.8 of 20.9 ms), which is a third of a 64-token chunk.
- Per GEMM: run it alone with parts compiled out (`ablate=("dq", "mm", "act")`) and read its cores' windows
  (`ablate=("ev_kt",)` with the profiling counters). Per attention kind and position: run the attention operator alone
  at (T, p0).
- Gemma E4B, 1152 tokens at p0 = 0: GEMMs take ~60% (gate/up is the largest, MAC-bound), norms ~17% (the fp32 residual
  is read and written per update, near their DMA floor), attention ~10%, growing with the position (in full-attention
  layers the history is re-read per query pass, near the DDR ceiling, with each core taking it on both input channels),
  and ConfigureOps ~4%.
- Llama 3B Q4_K_M, 1024 tokens at p0 = 0 (252 ms; each kind's items alone, `artlite-probe --kinds`): GEMMs take ~79%
  (gate/up alone 36%), norms ~9%, attention ~6%, its cache records ~3%, and the design switches most of the rest. A
  layer whose V and down projections are Q6_K costs ~1.2 ms more than a Q4_K layer (planar GemmQd: one dequantizing
  core per column leaves 66 of 80 MAC columns, and 1024 tokens run as 1152), which is ~7% of the chunk.
- Other chips: Krackan Point and Strix Point have the same array at the same clock, also with all 32 cores busy, and
  Krackan has a faster DRAM path in every streaming and gather pattern (`artlite-probe`). Two costs that Halo hides are
  writes of parts of 64-byte lines (Krackan) and rows on separate 4 KB pages (Windows): aie-kernel-perf-optimization
  `reference/data-movement.md`, "DDR writes of partial lines" and "a row per page". The prefill writes whole lines, and
  a layout leaves room for the last window (`PlanarPlan.line_pitches`). Count partial lines from the dispatched shim
  BDs' row starts and ends: per 1024-token chunk, the 1B and 8B write none, Gemma writes none, and the 27B writes 8.2 M
  (its gdn_in's 96-column windows do not fit in L1).
- Platform throttles: a Krackan Point laptop asserts PROCHOT (the whole SoC drops to its lowest clocks) within about a
  millisecond of each GEMM that runs its MMULs at 35-51% of their peak while it streams weights (the Q4_K GEMMs become
  2.3x slower), on any power source. MMULs alone at that duty, DMA alone at 97 GB/s, the Q6_K GEMMs (29-33%), the
  attention and the norms do not trip it. So the prefill's dense GEMMs are paced designs (`gemm.pacing`: a new one gets
  its class from `prefill.gemm.gemm_op`; an MoE layer's experts and `gemm_qd_op` GEMMs are excluded), with their levels
  calibrated per machine (`prefill.pace`) on random activations. The array's current follows its operands' bits (Strix
  Halo: 26-29 W socket power on zeros vs. 35-36 W on activations), and a GEMM on the zeroed buffers of a prefill that
  has not run a chunk yet does not trip it. The calibration probes every class because each class throttles
  independently, and a model's largest class can be one that never trips and that pacing hardly changes (the Q6_K
  classes of Llama 3.1 8B and Qwen3.8 27B). A design-wide runtime switch is free only as one branch per item between
  two copies of the core's loop nest; branches around each acquire cost GemmQ 3%.
- Levers that worked: keeping the A strip resident through K parts (`prefill.gemm.resident_k_part`); reading each
  weight byte once (header units); more queries per attention pass where L1 allows (sliding window: 2 blocks of 32); a
  broadcast KV stream on both of each core's input channels (full attention at 30K: -41%); a KV head's streams for 8
  cores instead of 4, each on 64 queries of one head, 32 with hi + lo Q (`prefill/attn/groups.py`: at most half the
  cache's bytes a token, Llama 8B's 2048-token chunk at 28K 3.56 -> 2.08 s, Qwen3 0.6B's 4096-token one 3.67 -> 1.88 s;
  it leaves cores without queries in a short chunk of a model with few query heads per KV head, so the prefill picks
  the attention per chunk size by estimate); the last token from the prefill's last layer; overlapping the first
  chunk's inputs; 1024-token sub-chunks for chunks built from them (Llama: GEMM items of 1024, fewer fills and
  configurations); and GemmQ (4 MAC rows) on every 16-row tile format, whatever its K chunk (Q4_0 / Q4_1 tiles of 1024
  columns, with the header expanded per k-tile slot; their planar GemmQd padded 1024 tokens to 1152 on 3 rows, and
  switching took a 4096-token chunk from 507 to 465 ms). Levers that did not work: a C ping-pong with one C object, and
  deeper FIFOs on DMA-bound operators.
- GEMMs as one item over the chunk (qwen35's `_whole_plans`; M = the chunk's tokens rounded to 3m) instead of an item
  per sub-chunk: no per-item startup, and with few passes their weights stream once a chunk (`w_res`: passes outer,
  each pass's weights one memtile object that the token chunks repeat, A in K chunks beside it). Qwen's output
  projections at 4096 tokens: 4.74 ms per layer as sub-chunk items, 4.11 as one chunk-major item, 2.45 with `w_res`;
  Qwen4's 4096-token chunk 2.78 -> 2.66 s. Such an item writes all M rows (4096 tokens at m 96: 4320), so its output
  buffer needs their room (Inkling's `n_rows`). A small-N GEMM (a router, a shared expert) per sub-chunk re-streams all
  its weights each time and runs far below its port (the router: 75 MB a layer at 4096 tokens). A tile-major input
  projection of at most 32 rows can run passes of 32 instead of 64, half the weight bytes (`plan_phase(short=True)`):
  Inkling's controllers' downs (16 BFP16 rows a column, fp32 sums of 8 plane pairs) go further (`panels=True`): one pass
  of the 16 rows, its output as 8x8 fp32 panels without padding (256 bytes a column and 8 tokens). 35 us per item of 256
  tokens against 47 in passes of 32 rows, 290 against 335 per item of 4096; and the blend that reads them takes 314 us
  per 1024 tokens instead of 395: 8 tokens' gates are one 2 KB run of the shim, not 32-byte runs between padding. With
  its states in whole rows too (`l1_layout.interleave_pools`: the memtile deals each row out to the columns) it takes
  274 us.
- An MoE layer's limits (`moe.prefill`; Qwen3.6-35B-A3B's 4096-token chunk takes ~1.8 s, the expert GEMMs the largest
  part), for a design built from scratch:
  - A work item of a fixed 192 pairs streams its expert's weights once, so hot experts stream their weights again
    (Qwen3.6-35B-A3B: 1.45x the experts hit at 4096 tokens). Items of an expert's size (more tokens per weight pass) do
    not fit GemmQd's L1 (A, D, C and the SiLU scratch at 64 tokens per MAC row); two columns that run two items of one
    expert at the same time read its weights once instead (`moe.plan`'s pairs: 31% of MiniCPM5's items at 1024 tokens,
    75% at 4096).
  - What the expert GEMMs wait for is each item's inputs, not the weights: every column loads its next item's rows at
    once, while its MAC cores stand. MiniCPM5's gate / up at 4096 tokens, ms a layer: 13.2; 12.5 with the memtile's
    strips as a ring; 12.1 with an item's inputs pushed one item early; 10.9 with the pairs of columns started a quarter
    of an item apart (aie-kernel-perf-optimization `reference/data-movement.md`). The weights' bytes over the port's
    speed had promised more than halving them gave: measure a GEMM with its streams emptied before planning by bytes.
  - The host's step between a chunk's pieces (the routing, the work lists, the control streams) is C++
    (`csrc/artlite/moe_host.cpp`): what of it runs before the NPU can go on is dead time in every layer. The routing
    runs in slices on the kept worker threads (`pack::run_kept`), the rest on one thread.
  - The down projection's outputs (4 KB per pair as bf16) are ~40% of its bytes and ~80% of the combine's. Rows of bfp16
    blocks (`y_bfp16` of the down and of the combine) take 9/16 of them, where each C object's per-token run is made of
    whole blocks that the DMA can move (`y_fits_bfp16`: multiples of 32 values; Q6_K's 11-row tiles in pairs give runs
    of 88 and stay bf16), at one more rounding per value: whole prompts of 2048 tokens and more 1.2% (35B-A3B) to 2.9%
    (MiniCPM5) shorter, with a KL below that of one bf16 step on the embeddings. On 2 MB pages what counts is the bytes,
    not their order: reading each token's 8 rows as one run (token-major) left Qwen4's combine at the same time (on 4 KB
    pages the pages a row visits count too: the down's mini-blocks, aie-kernel-perf-optimization
    `reference/data-movement.md`).
  - The router (32 experts x [hi, lo] plus the shared gate's pair: 66 rows a column) runs in one pass of 10 tiles
    (`moe.gemm.router_tiles`: fp32 C at m 64 fits L1 one deep, drained while the next token chunk's MACs run), each
    weight k-tile against both planes of x in turn (`k_rep`), its row pairs summed by a vectorized epilogue
    (`c_pairs`): 1.04 ms per layer at 4096 tokens, against 2.28 ms in two passes that streamed every k-tile twice.

## Pitfalls

Besides the pitfalls in AGENTS.md (kernel names, the 2 s limit), the NPU pitfalls in `docs/development.md` (statics,
host writes and flushes, the 4 GB limit) and those in aie2p-coding `reference/dma.md` (join offsets, memtile channels,
chained fills within 14 shim BDs, zeroed strides of size-1 dimensions):
- A GemmQd must stay within 64 passes per block.
- A bigger Worker `stack_size` takes L1 that the operator's budget must still fit.
- Test fixtures: the overlay's capacity must hold a chunk plus its padding (`max_positions`).
- A K that is half a chunk short of whole chunks (a hidden size of 2560, an ffn of 3584 at kc 1024: the image's
  `Region.half` regions, `tails`): the GEMMs read rows of `K_in`, so the buffers their A panels come from (the norms'
  `out_pitch`, HP) must have rows of `prefill.gemm.input_k` of the regions that read them, never the padded K (a padded
  pitch silently misreads every row after the first). The regions that read one buffer must either all be half regions
  or none of them.
- A chunk's configurations replace the overlay's code pages, so a paged overlay (Qwen3.6-35B-A3B, Occamy) whose
  device is not marked stale runs stale pages and hangs (TDR) at its second dispatch after a chunk. A prefill's `run`
  marks it (`ChunkPrefill._launch`, also where an exception of a hook or of `halt` stops the chunk); code that calls
  `pf.lib.run` itself sets `dev.stale = True` in a `finally`.
- `Library.run` pins its calling thread to the CPU of the NPU's interrupts (`irq_cpu`), so a thread that a hook starts
  inherits that one CPU for good (a `ThreadPoolExecutor` spawns its worker at the first `submit`): give host workers
  `portable.start_cpus` as their initializer (native ones: `unpinned`, `csrc/artlite/platform.h`).
- A GEMM's weight argument spans its region's 8 columns, which in a column-major image is nearly the whole image
  (Llama 8B: 4.3 GB, past the 4 GB argument limit). `TileImage` lays out a column-major image in blocks of whole layers
  under 3 GiB (`BLOCK_BYTES`), and the decode's weight runs use one task per block.

# Pipelining playbook

What decides a loop's II once its source follows `SKILL.md` section 2: the two pipeliners, their register
rules, shared ports, panel streams and dependence chains. Read it when a loop runs above its bound, is not pipelined
or spills.

- **Two pipeliners.** Pre-RA (MachinePipeliner) plans an II that register allocation may then break with spills and
  moves; post-RA schedules real registers. `AIE_PREPARE_FOR_POSTPIPELINING` skips pre-RA. Try with and without it, and
  in two statement orders (the same values gave II 11 vs. 13; one GEMM MAC loop got II 41 without it and 60 with it).
- **The search windows.** The post-pipeliner tries IIs up to 60 (`-aie-postpipeliner-maxii`, a flag for the whole
  file), and the pre-RA pipeliner skips a loop whose MII exceeds 27, unless the loop has an II target
  (`AIE_TRY_INITIATION_INTERVAL(N)`: it searches up to N; the residual norm's update of 4 deltas runs at II 80 with a
  target of 95). Split a body that neither takes (fission), or give it fewer operations per iteration. Where that is not
  possible, `AIE_PREPARE_FOR_POSTPIPELINING` still pays: `gemm_q`'s pack of 11-row tiles in 4 slots (mv bound 70)
  kept 2 spills instead of 9 and took 13% fewer cycles a call.
- **Post-RA register rules.** Every value must be consumed within II cycles of its definition; the pipeliner never
  rotates a value through two registers and re-allocates only iteration-local values (it renames no `dm`). Therefore:
  - carry nothing in vector registers across iterations (no software prefetch into `x`), and hold nothing across the
    loop: store a result before it, not after (the prefill attentions' rescale held its 64-lane new maxima for a store
    after the loop: II 14, 8 once stored before it, `al::rescale`);
  - load an operand once per use where a chain needs it at several stages and the load slots have room: a
    chain of three products on the same codes ran at II 14 with one load of them, at 3 with a load per product
    (`formats/iq4.w.cc.jinja`);
  - avoid variable pointer offsets (selects, index math): they need `m` / `r` registers that re-allocation cannot add;
  - make load / store independence provable (distinct `__restrict` parameters, `SKILL.md` section 2).
- **II above ResMII without spills?** Look for a shared port first: the post-pipeliner's ResMII counts slots only, so
  "out of resources" at every II up to the final one means a port is the bottleneck (`variant_search`'s `port` column,
  aie-kernel-perf-optimization R7). Then look for a loop-carried value, a pointer used at both ends of the iteration,
  or an unprovable memory dependence. Only then blame the register file (`machine-model.md` "Worked example": II
  42 -> 32).
- **Move a pointer once per iteration, after its last load.** A 512-bit load's immediate offset ends at + 448: for the
  next plane at + 512, Peano folds the step between two groups of loads into a post-increment, which puts all of them in a
  chain. GemmQd's Q5_K dequant stopped pipelining at 64 rows only (69 cycles an iteration), with II 24 in the other
  sizes, whose steps go to a `dj` register; with the pointer inside the iteration's range it takes II 25-26 in all of
  them. Compile a loop in every size that the designs use.
- **A store that may alias the next iteration's load makes the whole body a recurrence**, and neither pipeliner takes
  the loop. It hides in accumulators read and written through one workspace pointer, or in a temporary and an input
  that derive from the same one. Local `__restrict` pointers and different bank qualifiers do not separate them;
  distinct `__restrict` parameters of an `always_inline` function do, also when both get the same pointer (true only
  where no iteration touches another's elements). The norms' pass A (`prefill/norm/pass_a.cc.jinja`) takes 140 cycles
  this way and 341 through one pointer, the residual norm's panels, split at a temporary, 948 against 1615. A later
  loop that reads what such a function wrote takes a plain pointer: through a `__restrict` one its loads may move above
  the stores. The debug build prints both bounds per loop (`-mllvm -debug-only=pipeliner`: `MII = ... (rec=R, res=S)`);
  `rec` far above `res` is usually such an alias.
- **Pop constant bfp16 operands instead of assembling them.** A panel built in the loop from a mantissa load and a
  constant exponent (`b.mantissa = load; b.exponent = e8(0x85)`) pins its `ex` register pair, and the next
  iteration's loads into the same `x` register wait for the MMUL that reads it (RecMII 33). The same panels stored as
  bfp16 blocks and popped from a `BIn` stream reach II 18, the floor set by the panel pushes (`decode/design.py`
  `_ohp`). Each assembled panel also writes its exponent with two moves (`mov el`, `mov eh`) on the move slot:
  Q5_K's `_q5k_mm` (17 panels at 5 exponents an iteration) is bound at II 30 by them, 25 with its h panels at one
  exponent.
- **Load loop-invariant constants that spill.** Masks or coefficients held in registers across a loop compete with the
  iteration's values: the compiler parks them in accumulator registers and moves them back every iteration (`vmov x,
  bmlh`). Stored as a small L1 table (two copies, walked with `add_2d_ptr` so that the loads cannot be hoisted), they
  become iteration-local loads on idle load slots: the Q3_K decode MMUL loop went from II 20 with 3 spills to II 13
  with none (`formats/q3k.mmv.cc.jinja` `_q3k_mm`). Inlined into a large kernel, the walk itself can become a loop-carried
  pointer; an address that is constant but not provably so (`t + 32 * (j >> 30)` with `j` below 2^30:
  `operators/kmath/composite.situ_nd.cc.jinja`) keeps the loads in the iteration.
- **A trip count that becomes a runtime value can take the schedule with it.** With a constant count the compiler proves
  that address constant, hoists the loads and spills them (16 reloads an iteration, II 53 all the same); with a runtime
  count the loads stay, and in the prefill's gate / up the loop does not pipeline: 104 cycles a step, a full strip's
  epilogue 3750 cycles instead of 2123, with every output right. Loading them before the loop (`hold=True`) gives
  II 53 for both. After such a change measure every loop of the kernel, full trips included
  (`schedule_ledger measure` with the source before and after).
- **At most two bfp16 panel streams per loop** (there are 2 `lf` registers). A third `BIn` stream's load state is
  spilled and reloaded every iteration: three streams (Q, K hi, K lo) run at II 12 per d-block, whereas two loops of
  two streams each run at II 4. With K stored as [d-block][hi | lo] (one stream), a single loop pops each Q panel once
  for both halves: II 4 for 4 MMULs (R13). All of a stream's pops sit on one load slot, each with a `vlda.fill.512`
  that unrolling does not amortize (`machine-model.md`). That gives one panel per 2 cycles, so a loop whose MMULs
  each pop an operand is bound at 2 cycles per MMUL; reuse every popped panel for two or more MMULs (R13). Output
  streams behave the same way: the push / flush chain of one `BOut` bounds a loop that pushes two panels per
  iteration at II ~16-17 (slot bound 7), and two `BOut`s share the one store FIFO, whose state is spilled around every
  push (II 22; the router norm's hi and lo panels are not pipelined at all: 62 cycles, bound 14). A push stores 64 bytes
  and leaves 8 in the FIFO, so a loop of 8 pushes an iteration needs one flush, not 8 (`fifo_st_push` / `fifo_st_flush`:
  7 `rm` ops less, GemmQ's `_dq`).
- **Pop each panel right before its first use.** The order of the statements decides how many popped panels live at a
  time: a loop of four chains over both planes of Q and of K (12 pops, 24 MACs) spilled with its pops ahead of the MACs
  (II 34-50) and reaches its bound of 24 with each pop ahead of the first MAC that reads it (the group attention's
  `scores_steps`, `prefill/attn/groups.py`, derives that order from the list of MACs).
- **Hold panels across a loop in 1-D arrays**: `BV P[2][4]` popped before a P V loop spilled a panel every iteration
  (II 13), whereas the same 8 panels held as four `BV x[2]` arrays reached II 8, the MMUL bound.
- **Chains**: a single long dependence chain (dequant -> scale -> MAC) has an II about equal to its latency. Unroll it
  2x into independent chains and pipeline post-RA (a fused dequant GEMV went from 14 cycles per group to 13 per two
  groups). 4x bodies exceed what the pipeliner handles (> ~70 bundles). Where a chain starts with work on the
  iteration's own constants (load a group's scales, split them, broadcast them) and two copies of it spill, prepare the
  next iteration's constants in the middle of this one: load the first ones before the loop, copy `n` to `s` at the
  top, and try each place for the preparation (GemmQ's `_dq`: II 24 / 28 / 26 -> 20 / 26 / 23 per 8 panels, the best
  place and register hint another for each format). The last iteration's load then reads one step past the table.
- **Output fusion**: compute several outputs that share a loaded operand in one loop (4 GEMV rows: II 4 vs. 3 per row)
  until accumulator pressure causes spills (8 rows did). An epilogue fused into a loop that is already near its
  register budget spills instead (a row maximum folded into Q K^T's epilogue).
- **`AIE_LOOP_IGNORE_MEM_DEPS` also drops the ordering of spills and reloads**: a spilling loop computed garbage with
  it. Use distinct `__restrict` parameters instead.
- **`AIE_TRY_INITIATION_INTERVAL(N)`** finds schedules that the default search misses (`gemm_q` header copies II 9 ->
  6, gather loops 40 -> 29 and 28 -> 21): try it on every loop above its bound (`loop-hints.md` "Which hint to try").
- **Short trips**: a pipelined loop peels NS - 1 iterations into its prologue and epilogue, so for a few iterations
  the ramp can cost as much as the steady state.
- **Global flags** (`-aie-postpipeliner-maxii` etc.) apply to every loop in the kernel file. Tune per loop instead
  (`loop-hints.md`).

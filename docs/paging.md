# Universal programs: cores that load their own code

An AIE2P core runs only the code in its own program memory, and that memory holds 16 KB. Artlite runs each model on a
few static designs whose cores execute commands (overlays), so a core must hold the code of every command it may
receive. When that code does not fit, the cores load the part they need next themselves, as **code pages**, while the
design keeps running. A design then becomes a universal program: one configuration for every operation, whatever the
size of its code.

The cores of the vision overlay run 65 KB of code in their 16 KB, those of the DiT overlay 60 KB, and most decode
overlays keep the kernels of their weight formats in pages.

The idea in five points:

1. A core's program is **resident code**, which never changes, and one **page** at a time in the **slot**, the
   program memory after the resident code.
2. A page travels as control packets into the core's own **TileControl** port, which writes them into program memory
   while the core sleeps.
3. The packets come either in the core's input stream, where the host placed them (the vision and DiT overlays), or
   from the core's memory tile, which the core asks for them (the decode overlays).
4. Resident code calls page code only through **state words** that the page writes as it loads: its id and the
   addresses of its entry functions.
5. Each page is linked from the same object file as the resident code, at the slot, and checked against the core's
   ELF.

## The problem: 16 KB of code per core

### A classic design

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-classic-dark.svg">
  <img alt="A classic mlir-aie design: aiecc builds a PDI and insts.bin; the command processor writes each tile's code, data, locks, BDs and routes, then each run streams the data from DDR through the shim and memory tiles to the core and back; another operator needs another configuration" src="images/paging-classic.svg">
</picture>

An mlir-aie (IRON) design describes one operator. Peano compiles its C++ kernels, and aiecc places the design's
workers on cores, routes its ObjectFifos through the stream switches and links one ELF per core. Two artifacts come
out:

- **the PDI**, the configuration of every tile it uses: each core's program memory (its ELF's code), its data memory,
  locks, DMA buffer descriptors (BDs), and the stream switches' routes;
- **insts.bin**, the runtime sequence: what the NPU's command processor does per call, which is to program the shim
  tiles' BDs, start them and wait for them.

Every arrow in the figure is fixed by the configuration. At run time only data moves: from DDR through the shim tile's
MM2S channel (memory to stream) into the memory tile's S2MM channel (stream to memory), on to the core's data memory,
and back the same way. A DMA channel walks a chain of BDs, and locks hand each buffer between the DMA and the core.

A different operator is a different design, and loading one costs a reset and a full configuration of the array:
about 80-90 µs per change of design. A model that runs dozens of operators per step cannot afford that between each
pair.

### An overlay: one design, the program in commands

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-overlay-dark.svg">
  <img alt="The vision overlay: each row of 8 cores receives a broadcast B stream of commands and weights from one shim tile; in each column the memory tile sends the A stream to its 4 cores and receives their O streams, and the shim tile fills and drains it" src="images/paging-overlay.svg">
</picture>

Artlite's vision overlay is configured once, and every operation of Stable Diffusion's UNet and VAE decoder, and of the
models' vision and audio encoders, runs on it. Every stream runs on every call:

- **B** (green): each core row has one broadcast stream from a shim tile (columns 0, 2, 4, 6 for rows 2-5) to the
  row's 8 cores. It carries the commands, and the weights of the row's channel slice. One read of a weight feeds 8
  cores.
- **A** (blue): each column's memory tile holds the activations of that column's tokens and sends each of its 4 cores
  the objects it needs.
- **O**: the cores' outputs go back to their memory tile.
- **Fills and drains**: the shim tile moves activations between DDR and the memory tile.

Each core runs one main loop. It takes a command from its B stream and calls the code for it: a GEMM, a convolution,
an attention, a normalization. The host builds each dispatch's transaction: the memory tiles' tasks, the B runs and
the locks that hand one operation to the next. Changing what the cores do costs nothing, as long as the main loop
holds the code for every command.

The DiT overlay, which runs MOSS-Image's diffusion transformer and VAE decoder, has the same streams. The decode
overlays of the language models are built differently, since two cores of each column walk a step's weight tiles
(`docs/code-map.md` lists their parts), but they face the same limit.

## Resident code, a slot and pages

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-budget-dark.svg">
  <img alt="Program memory of a vision overlay core: 9088 bytes of resident code and eleven roles of 2224 to 7088 bytes need 66592 bytes, 4.1 times the 16 KB; with pages, each role is linked at the slot after the resident code, which has 7296 bytes, and loaded one at a time" src="images/paging-budget.svg">
</picture>

The vision overlay's cores need 65 KB of code: the main loop with the GEMMs and convolutions, and eleven **roles**,
each the code of one kind of operation: attentions of several head sizes, the norms, the epilogues of particular
GEMMs. An operation runs the code of one role, so a core never needs two roles at once. Each role becomes a page:

- The **resident code** is aiecc's link of the core: the startup code, the main loop, everything every operation
  needs, and the **pager**, a small function that triggers a page load and waits for it. It stays in program memory
  for the life of the configuration.
- The **slot** is the program memory after the resident code, 7296 bytes here.
- A **page** is code linked at the slot and loaded into it when an operation needs it. A new page overwrites the
  previous one. Pages are numbered from 1, the **page id**.
- A page's **entries** are the functions resident code calls in it, at most three per page.

The largest role, LayerNorm with the GEGLU and GELU epilogues of the GEMMs that follow it, leaves 208 bytes of the
slot free.

### Paged cores in Artlite

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-cores-dark.svg">
  <img alt="Each kind of paged core against its 16 KB: the vision overlay core, 9088 bytes resident and 11 pages up to 7088 bytes, 65 KB in all; the DiT overlay core, 1120 bytes resident and 8 pages up to 10688 bytes, 59.7 KB; Qwen4 35B-A3B's decode helper core, 9728 bytes resident and 18 pages, 59.5 KB; its main core, 12576 bytes and 7 pages, 30.4 KB; Swift 1.5's main core, 10960 bytes and 10 pages, 33 KB; LFM3's attention core, 4752 bytes and 3 pages up to 10720 bytes, 21.2 KB" src="images/paging-cores.svg">
</picture>

Each overlay pages a different kind of code:

- **The vision overlay** (SD 1.5, the vision encoders of MiniCPM-V, Qwen3-VL, LFM3-VL and Inkling 2, LFM3-Audio's
  encoder and codec, MOSS-Transcribe's audio tower) pages its eleven roles.
- **The DiT overlay** (MOSS-Image) keeps only its main loop and the pager resident, 1120 bytes. Every command kind is
  a page: the GEMM in its bf16, fp32, QKV and gate / up forms, the attention, the convolution, the group norm and the
  VAE's attention, 5.1 to 10.4 KB each.
- **The decode overlays** walk a step's weight tiles on two cores of each column, a main core (row 4) and a helper core
  (row 3). The GEMV kernel of each tile format is a page on both, and work that runs once per phase on the helper is a
  page too: the MoE routing, the residual stream's mixers, Qwen4's hyper-connection combines, its Engram and QSA
  kernels. Qwen4 35B-A3B's helper loads 18 pages, 3.7 times its program memory.
- **The attention cores** of LFM3, Flint and Inkling 2's decode overlays keep their kernels in two pages, a sub-step's
  query preparation and its attention over the cache (LFM3 adds a third for its convolution layers).

Which weight formats are pages is decided per model file (`decode.model.paged_formats`). A main core holds the kernels
of three formats. Of four, the one with the most bytes in the file stays resident and the others are pages; of five or
more, all are. Designs whose resident code is larger hold fewer: a design of 8 or 16 token slots, or one with rotated
(PARO) inputs, holds two formats and pages all of three, and an MoE design with wide tiles pages all of four. A screened
LM head's tile format, `Q6_KH`, is always a page, and with it every format but the largest, so even Llama 3.2 1B
Q4_K_M keeps its Q6_K and Q6_KH kernels in pages. The main and helper cores of Gemma 4 E4B, LFM3, Flint and Qwen3 0.6B
PARO fit without pages.

### Calling page code: the state words

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-entries-dark.svg">
  <img alt="The GEMV dispatcher compares state word 0, the loaded page's id, with the page it needs and requests the page if another one is in; it calls entry 0 through state word 1, the address of pgf0_q6_k in the slot, and an optional entry through word 2 if it is not 0, else its resident collect; word 3 is 0" src="images/paging-entries.svg">
</picture>

Resident code never calls page code by name. A page's last packets write the pager's **state words** in data memory:
the page's id and the addresses of its entries. Resident code compares the id with the page it needs, requests the
page when another one is in, and calls an entry through its word. The resident code is therefore linked once, without
knowing where any page puts its functions, and each page may lay out its slot as it likes. The entries are ordinary
C++ functions with external linkage that only these words reach.

An entry can be **optional**: where a page would not fit with it, the link leaves it out, its word is 0, and the
caller runs resident code instead. The decode overlays' MoE formats collect their experts' tiles this way, on their
pages where there is room. The link reports every entry it drops, and the schedule ledger records the drops, so that a
lost optimization does not pass unnoticed.

A call of an entry the loaded page lacks would jump to address 0, which restarts the core and hangs the dispatch. For
debugging, `ARTLITE_PAGE_CHECK=1` builds the decode overlays' main and helper cores with a trap. Before each request,
the core points the words of the entries past entry 0 to a resident `pg_none`, and the page overwrites only the words
of the entries it has. A call of a missing entry then runs `pg_none`, which records the page's id in a word after the
state and returns. The host reads those words after each dispatch and raises an error that names the core, the page
and its entries. The check costs about 100 bytes of program memory and 0.3 ms of host time per dispatch, and works only
with Linux's driver.

## Writing program memory at run time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-paths-dark.svg">
  <img alt="Left: the host waits until the row's operations are complete, sends control packets from shim 1 to each core's TileControl port, and polls each core; the row idles. Right: the host puts the page into the row's B stream before the operation; each core streams it from its slots into the tile's TileControl" src="images/paging-paths.svg">
</picture>

Every tile has a **TileControl** port: a stream port that accepts control packets, each a write of 1 to 4 words to any
address of the tile, program memory included. Program memory can therefore be rewritten while the design runs. Who
sends the packets matters:

- **The host writes the code.** The packets come from a shim tile on a dedicated route. A program-memory write fails
  while the core fetches from it, so the host must first wait until the row has finished its queued operations. It
  then sends the packets and polls each core until they arrived. The array drains, and the command processor waits at
  every switch.
- **The core loads its page.** The page travels like any other data, ahead of the operation that needs it, and the
  core sends it into its own TileControl while it sleeps. Nobody waits for it but the core itself.

Artlite's cores always load their own pages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-packets-dark.svg">
  <img alt="A page as control packets: each packet is a stream header, a control header and up to 4 words; slot b0 holds the first 240 packets of the ln role's 443 packets of code, slot b1 the other 203, the state words, filler packets and last the wake-lock packet; each slot ends with TLAST" src="images/paging-packets.svg">
</picture>

A page on the wire is a stream of control packets of at most 6 words: a stream header (the packet id of its route), a
control header (a write, 1-4 words, an address) and the words. In order, the packets write the code into the slot (4
words of code per packet: 1.5 bytes on the wire per byte of code), the page's tables into data memory if it has any,
the state words, the core's loop end register (the hazards below say why), and last the core's **wake lock**, which
tells the core that its page is in.

## Transport 1: the page in the core's input stream

The vision and DiT overlays carry pages in the cores' input streams, the rows' B streams. Their host knows each row's
next operation, and the B stream already reaches every core of the row, so a page travels there with the commands and
the weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-steps-dark.svg">
  <img alt="Inside a core tile: S2MM 1 writes the page's two B slots; the core sees the page header, releases its MM2S 1 and sleeps on lock 9; MM2S 1 streams the slots through the stream switch into the tile's own TileControl, which writes the code into the slot, the state words and lock 9; the core wakes, frees the slots and later calls the page through its entry word" src="images/paging-steps.svg">
</picture>

The design gives each core a route inside its own stream switch, from its MM2S 1 channel to its TileControl (packet id
7 on every core), and a fixed BD chain on MM2S 1 over the B slots. The core never copies the page itself: its DMA
streams the slots, and TileControl applies them as writes. A page's first word is the stream header of packet id 7,
which no command kind equals, so the main loop tells a page from a command by it.

Three locks order the steps (the vision overlay's numbers; the DiT overlay uses 8, 9 and 10):

- **Lock 7** lets MM2S 1 send. The core releases it by 2, one per slot.
- **Lock 8** counts the slots sent. The core waits for both before it frees the slots for the next commands.
- **Lock 9** wakes the core. The page's last packet sets it. The core sleeps on it inside the pager, so it fetches
  nothing from program memory while its slot is being written.

A slot's BD ends the stream's packet at the slot's end (TLAST), so the packets are packed whole into each slot. Filler
packets fill the rest of a slot by writing the page's state values into the state words, which the state packet writes
again, and the packet that sets the wake lock comes last. TileControl applies about 2 bytes of packets per cycle
(1.9-2.4), whatever they hold:

| overlay | the page's packets | code per page at most | load |
|---|---|---|---|
| vision | two B slots of 5760 B | 7296 B, the slot | ~4800 cycles, 2.7 µs |
| DiT | two B slots of 9216 B, streamed as four halves | ~12.2 KB, the stream (the slot has 15264 B) | twice the packets |

The host's sequencer remembers, per row, the role or command kind its cores hold, and puts a page into the row's B run
before each operation that needs another one. A dispatch starts knowing none: another hardware context may have run
since the last dispatch, so each dispatch sends the first page it needs on every row.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-timeline-dark.svg">
  <img alt="Schematic of part of a transformer block on rows 2-5: with host role switches the norms run on rows 4 and 5 only, cross-attention on rows 2 and 3 only, and each switch drains the array; with pages every row runs every operation, a short page load before each change of role" src="images/paging-timeline.svg">
</picture>

Without pages, the vision overlay's code would have to be split between rows, for example attention on rows 2 and 3
and the norms on rows 4 and 5. A norm would then run on half the array, and self-attention would need rows 4 and 5
switched by the host and switched back. With pages every row runs every operation, and a row loads a role's page
whenever its next operation needs another role.

## Transport 2: the core asks its memory tile

The decode overlays are the other way round. Their cores walk a step's weight tiles and learn each tile's format from
its command, so the core asks for its page.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-memtile-dark.svg">
  <img alt="The decode overlay's main core sends a 3-word request from its stream port to its memory tile's TileControl, which queues the page's BD on MM2S 5; MM2S 5 streams the page from the memory tile's page store, which holds the main and helper cores' pages of BFP16, Q4_K, Q6_K and Q6_KH, into the core's TileControl, which writes the slot, the state words and the wake lock; the host loads the store in the dispatch's prologue when it is stale" src="images/paging-memtile.svg">
</picture>

Before a tile of a paged format whose page is not in, the core sends three words through its stream port: a control
packet that writes the page's BD id into the start queue of a memory tile MM2S channel. It then sleeps on its wake
lock. That channel streams the page, which waits in the memory tile's **page store**, into the core's TileControl. A
design of up to four paged formats keeps its store in the last 32 KB of each memory tile, on MM2S 5 with BDs 40-47.
Larger designs size their store by their pages, and some stream them on channel 4, or the main core's pages on one
channel and the helper's on another.

A load costs 86 cycles plus about 0.39 µs per KB of code: about 1.2 µs for a 3 KB format page. An attention core
loads its two pages in about 1.3 and 4.5 µs per sub-step.

| | the page in the input stream | the core asks its memory tile |
|---|---|---|
| overlays | vision, DiT | decode: main, helper and attention cores |
| who decides | the host, which knows each row's next operation | the core, which reads each tile's format |
| where the page waits | DDR, in the row's B run | the memory tile's page store |
| the core's routes | its MM2S 1 into its own TileControl | its stream port into the memory tile's TileControl; the memory tile's MM2S into its TileControl |
| a load | ~2 bytes of packets per cycle: 2.7 µs for two vision slots | 86 cycles + ~0.39 µs per KB of code |

### When a decode core loads a page

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-loads-dark.svg">
  <img alt="Schematic: the main and helper cores of a column share six Q4_K tiles, three Q6_K tiles, then the helper runs a phase without tiles from its HCC page while the main core has no tiles, then both share three more Q6_K tiles, for which the helper loads the Q6_K page again, and two BFP16 tiles; each change of format is a page load on both cores" src="images/paging-loads.svg">
</picture>

A core loads a format's page when a tile of that format follows tiles of another, so the number of loads depends on
how a model's layers mix their formats. Occamy 1.0, which pages all seven of its formats, loads 282 pages per step,
0.28 ms of a 44 ms step. A phase that has a separate page costs two loads, its page and then the format's page
again. Where a decode overlay's code goes follows from these costs (`decode/pages.py`):

- **Resident**: the control code, the per-tile path (the GEMV dispatcher, a tile's command, the slots' epilogues) and
  the kernels that every phase runs. In a page they would cost two loads per phase.
- **An entry of a format's page**: per-tile work of one format, optional where the caller has a resident fallback.
- **A separate page**: the work of a command or a phase that runs once per layer or step, loaded once per use.
- The resident code is closed: whatever is added to it shrinks every page's room by as many bytes, so an addition
  comes with a move of as many bytes into a page.

## Keeping the page store: the prologue

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-stale-dark.svg">
  <img alt="A timeline of dispatches: a prologue before the model's first decode step; a prefill dispatch of another hardware context, then a prologue; an idle gap of a second or more, then a prologue; another process's dispatch, then a prologue. The configuration band stays whole; the page store band is hatched from each event to the next prologue" src="images/paging-stale.svg">
</picture>

The page stores and their BDs are not part of the decode design's configuration: the host writes them. The firmware
restores a hardware context's configuration whenever the context runs, but nothing else, so the stores may be gone
after:

- a dispatch of another hardware context, such as a prefill, whose designs reconfigure the array;
- another process's turn on the NPU (Artlite's processes take turns, and each knows when another one ran);
- a second without dispatches: Linux's driver suspends an idle NPU 5 s after its last job, Windows gates the array
  after about 4.5 s, the whole system may sleep, and the array comes back with its configuration alone;
- a failed dispatch, after which the driver resets the context.

In each case the host queues a **prologue** before the next dispatch: the stores, their BDs, and each paging core's
page id cleared, because a configuration rewrites the slot's start with the startup code but leaves the state words
naming the old page. The prologue takes about 0.3 ms. On Windows, the system's own services hold contexts on the NPU
and may run between any two dispatches, so the prologue goes before every dispatch there (about 1 ms on Krackan
Point). The self-DMA overlays need no prologue, since their pages travel with every dispatch.

## How a page is built

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paging-link-dark.svg">
  <img alt="Left: the call graph of a core's kernel object; the control code reaches the main loop, the GEMM, the pager and a helper as ordinary calls, so they are resident; the main loop reaches ext_a and ext_ln only through state words, so ext_a and attn form page a and ext_ln, norm and geglu page ln; attn calls the resident helper. Right: aiecc's link has the resident code and then _main_init; each page's link has the same resident code and its .ptxt section at the slot, _main_init's address" src="images/paging-link.svg">
</picture>

Pages come from the same C++ source and object file as the rest of the core's program. Calls through state words leave
no relocation in the object, so the call graph itself separates the two kinds of code: what the core's control code
reaches through ordinary calls is resident, and what only a page's entries reach is that page's. A page may call
resident code (a math helper the GEMM also uses), but never the pager. `paging.link` builds the pages:

1. aiecc links the core's ELF as usual. Its code up to the startup function `_main_init`, which runs once and is linked
   last, is the resident code, and the slot starts at `_main_init`.
2. For each page, `paging.link` copies `kernel.o`, renames the sections of the functions that only the page's entries
   reach (`.text.f` to `.ptxt.f`), and links the copy with a copy of the core's linker script that places those
   sections at the slot. Every page is a separate link.
3. It checks the result against aiecc's:
   - the resident code and data come out byte for byte the same, and on every core that shares the pages they lie at
     the same addresses;
   - every page fits between the slot and 16 KB;
   - no page needs separate data: constant tables and jump tables are refused, or kept resident;
   - no page reaches the pager;
   - the deepest call, through the page entries, fits the core's stack;
   - the pager acquires the wake lock and has no jumps (the hazards below say why).

The link runs once per design and its result is cached next to the design.

## Hazards and their guards

| Hazard | What would go wrong | Guard |
|---|---|---|
| Program memory written while the core fetches | The fetch wins and the write fails (SLVERR, AM027) | The core sleeps on its wake lock from just after the trigger until the page's last packet |
| An acquire in a jump's delay slots | The core fetches the jump's target before the acquire completes, so it runs stale code | The wake lock is acquired only in the pager, which has no jumps (`check_pager`); page code is entered after the pager returns |
| A loop end of another page | A zero-overhead loop's setup may write its count before its end; until the new end is in force, the fetch loops back at the end of the last loop the core ran. In one program no loop ends there, but the previous page's loops end anywhere in the slot: page code runs twice, giving wrong values and no hang | Each page writes the core's loop end register with its reset value, no instruction's address, before the wake lock |
| Code overwritten while it runs | A page replaces a function still on the stack | Pages lie above the resident code, only resident code requests a page, and no page reaches the pager (`link`'s call graph) |
| Writes past 16 KB | They land in the tile's other registers and break the core | `link` refuses a page that does not fit |
| Page data | Data memory holds only the resident ELF's data | `link` refuses a page that needs separate data. A table a page reads stays resident, kept alive by a read in resident code (`gemv`'s `_keep`), or the page writes it into a buffer the design placed for it (`Pager.data`: the IQ formats' gather tables) |
| Cores that share pages but differ | A page linked against one core's addresses calls the wrong code on another | `link` checks every core's resident code; the decode main cores take `COLS` + their column rather than the column, whose constant 0 the compiler would fold into a smaller control code on column 0 |
| A call of an entry the loaded page lacks | A jump to address 0 restarts the core and hangs the dispatch | Optional entries are 0 and their callers test the word; `ARTLITE_PAGE_CHECK=1` traps every other such call |
| The decode pager's scratch | Before a page request, the GEMV's pager writes the tables its pages read into the first 192 B of the scratch it is given (`_keep`), so state kept there across a page switch is lost | Code whose state outlives a page switch keeps it past those bytes (`decode.qsa.GS_KEEP`) |
| A stale page after a configuration | A configuration rewrites the slot's start but keeps the state words | The prologue clears the page ids (memory tile transport); each dispatch sends the first page it needs (input stream) |
| A packet across slots | A slot's BD ends with TLAST and cuts the packet | `Pager.slots` packs whole packets per slot |
| A dispatch ending with tasks queued | The next dispatch rewrites the BDs, and the queued task streams its data: a page twice or out of place | The vision and DiT overlays end each dispatch with the last push of every channel complete |
| The page store lost (memory tile transport) | Another context, another process or an idle NPU leaves the store or its BDs gone | The prologue before the next dispatch |
| A full task queue (memory tile transport) | A push to a full queue is dropped | One channel serves at most 4 cores, with one request in flight each |
| A queue shared with waiting tasks (memory tile transport) | A task that waits for the cores blocks the page the cores wait for | Pages have a dedicated channel |

## What it costs and what it buys

Measured on Strix Halo:

| | |
|---|---|
| a page in the input stream | two 5760-B slots in ~4800 cycles (~2.7 µs), whatever the code in them |
| a page from the memory tile | 86 cycles + ~0.39 µs per KB of code |
| the prologue | ~0.3 ms, only when the store may be gone |
| SD 1.5 UNet step at 512x512: host role switches, then pages | 108.3 ms, then 104.4 ms: 868 page loads take 1.65 ms of it, ~1.9 µs each on the critical path |
| Llama 3.2 3B Q3_K_M decode step: one format's tiles on the helper core alone, then three formats as pages | 32.4 ms, then 32.15 ms; the main core's free program memory 240 B, then 2.4 KB |
| Occamy 1.0 decode step | 282 page loads, 0.28 ms of 44 ms |

Pages cost time only where code changes: a load sits on the critical path of the core that waits for it. What they
buy is the freedom to give every core every operation, and kernels that would not fit beside each other: the vision
overlay's eleven roles, the DiT overlay's command kinds, ten weight formats on Swift 1.5's cores, Qwen4's helper phases.

## Looking inside

- `python -m tests.program_memory APP` shows, per design and core row, the resident code, the slot, each page's bytes
  and room, the optional entries the link dropped, and the deepest stack chain through the page entries (no NPU
  needed). `--all --below 512` lists the fullest cores of every app.
- The schedule ledger (`tests/schedule_ledger.jsonl`) keeps each paged core's slot, page bytes and dropped entries, so
  a page that grew or an entry that dropped shows up in the ledger's diff.
- A hang's report (`artlite.coredump`) names the page each core holds and resolves a program counter in the slot to
  the function of that page.
- `python docs/paging_diagrams.py` draws this page's figures. Their byte counts are copied from
  `tests.program_memory`'s output.

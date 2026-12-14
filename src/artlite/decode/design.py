"""The decode overlay shared by the models run on host-built transactions (qwen35, gemma4, llama): one design whose
cores interpret their inputs, run by host-built transactions (``artlite.overlay``), computing up to ``SLOTS`` (4) tokens
per stream of the weights (8: "Designs of 8 slots"). A model's design (``DecodeOverlayOperator`` subclass) adds its own
cores (qwen35: the GDN and attention cores; gemma4, llama: the attention cores) to the main and helper cores of every
column:

- main (c, 4): the GEMV phases: X objects, its half of every weight tile (``gemv``: super-blocks 0, 1), residuals,
  outputs (C), with ``msg`` a phase's rows to another core (M), with ``relay`` another core's outputs (R) to C;
- helper (c, 3): by commands of the main core (``CMD``, through shared memory, answered on ``RES``): a phase's input
  objects (read from the main core's memory: the slots' x panels into its own, the sum panels into the main
  core's (``gemv``), the norms' 1 / rms), the other half of every tile (super-blocks 2, 3, read
  from the main core's A object), its partial rows back. (Program memory: each core holds the GEMV kernels of every
  format, so the rest of the work is split between them.)

Streams (shim channels fixed: ``ENDPOINTS``): A (weight tiles, norm-weight objects) shim MM2S 0 -> memtile -> main;
X (activation objects, other cores' objects) shim MM2S 1 -> memtile -> main (and the model's cores); C (main's outputs,
objects of ``C_LEN`` bf16) -> shim S2MM 0; D (a model core's outputs) -> shim S2MM 1.

X objects (``XB`` bytes: ``META`` metadata words, then a payload; a phase's input in DDR, its layout, the main core's
program per object): ``decode.protocol``, which declares the words, flags and ids the cores and the host share.

The cores' kernel source: ``design.cc.jinja`` and the feature parts it includes (``design.<part>.cc.jinja``: ``rows``
the main core's row epilogue, ``post``, ``rot``, ``moe``, ``states``, ``hc``, ``qsa``), and ``gemv.py``.

MoE (``moe``: an MoE model's FFN; its transaction: ``qwen35.overlay``): the X stream is packet-switched (``XID``),
its shim channel also carrying control packets into the shim's own TileControl (``moe.route``); the decode's K groups
stop at ``max_k`` (2048), and the x / sum panels have one chunk more, the side chunk. Per layer:

- the input phase (F_NORM) has dedicated block kinds (the block word's B_*): the shared expert's gate / up (B_GU),
  the router's [hi, lo] rows (B_PAIR: their sums go out, fp32), the shared expert's gate (B_PAIR, B_KEEP: its logit
  stays in the state, S_SG);
- the route object (F_ROUTE: the 8 columns' logits as its payload): the helper routes (``moe.route``), the main core
  emits the control packets and the expert object's metadata (rbuf);
- the shared expert's down (G 2 row groups; F_WS: times the gate's sigmoid; its panels in the side chunk, M_XC0);
- the expert object (F_EXPERT, written by the column itself: its items, M_NT their A objects for the other cores): the
  main core's sub-phases (S_NSUB passes of the program's one pass body, which a phase runs once; S_NSUBC: each set up by
  the helper from the plan's templates, ``hsub``): per item and half, gate / up on the input phase's panels and 1 / rms
  (F_HOUT: its h as [h | h] strips in the hold buffer; rotated experts: the half's rotation object after its tiles, its
  last "tile", on which the helper rotates h in place, ``hrot``), down on two strips of the hold buffer in the side
  chunk (G 4 row groups: a tile's 4 blocks of R rows are separate rows; F_WS: the item's weights; F_ACCUM: into acc,
  fp32 [slot][hidden] in a model core's scratch, ``_acc``; F_ACC0 stores; F_EMITA: acc out, per 128 rows and slot);
  the page of an expert format of 16-row tiles collects their tiles where it has room (its second entry, ``pgx``:
  ``experts``);
- the combine (F_COMB): its input objects are, per slot and half of the column's residual slice, the 8 columns'
  partials of it, which the helper sums and adds into the residual (K_ACC); the residual then goes out (rotated
  inputs: as the next layer's copies, F_ROTE). A rotated design's routing is a page of the helper (``route_page``).

  A slot's partials are exact sums: every expert half's rows go onto the slot's grid (2^-14 of its rms' binade, from the
  input phase's 1 / rms, the same on every column) before they add into acc, and the combine sums the columns' (fp32)
  before it adds them into the residual, so that a slot's FFN output does not depend on how the union of the step's
  experts is dealt to the columns (``moe.route``), nor on the other slots of the step.

Designs of 8 slots (``slots=8``: a dense model whose formats run at 8 slots, ``gemv``): x per k block one panel of the
8 slots' single bfp16 rows (``gemv``'s "Designs of 8 slots"; the sum panels a hi and a lo panel each), an input object
of ``obj_k`` 256 k ([k block][slot 8][8] bf16; a strip of the helper's is a super-block), a norm-weight object over 16 of
them, a row tile's outputs [g][slot 8][r 8]. The residual goes out as the next input's x lies ([k block][slot SP][8]: a column's
whole rows in DDR, where a slot's objects scattered 16-byte rows, ~22 us a phase at S 8). L1 (the main core's own regions are its 4-slot design's at twice the
slots, but the residual): the main core's workspace holds the residual of slots 0 .. 3, the helper's memory that of 4
.. 7 (``hres``: the main core's south neighbour), the helper's scratch (its GEMV scratch and a K group's 16-k sums),
the sum of squares and the B operands of the 16-k sums (``ONEHOT``) lie in the core south of it (``HS8_ROW``: the
model's core there leaves it room), the main core's activation table in the helper's memory (``ACT8_AT``): the main core
holds a second X object, so that the next object comes in while the helper converts this one's strips (at 8 rows per k
block the objects double). With gather tables (paged formats, tiles
of more than 16 rows, gate / up windows) every byte counts: the cores' buffers pinned (``l1_8``), one X object, one activation
copy, smaller stacks (``STACK8``: the pages' frames counted, ``operators.checks``), the residual's pitch 16 past a row.
Their memtiles' channels leave a side 14 BDs: each core half's pages have a dedicated channel (``pg_split``). No post
or packed designs. An MoE design of 8 slots routes on two route objects (slots 0 .. 3, then 4 .. 7, the second's helper
deals the union), a column's up to 10 items in two chains of 5 on the experts' shim BDs (``moe.steps``: a second control
task rewrites them once the first chain's last BD releases shim lock LOCK_CH); acc holds slots 0 .. 3 in the attention
core's scratch and 4 .. 7 in a model core's (``ACC8_AT``), which the helper adds into and emits through its x panels.

Designs of 16 slots (``slots=16``: a step's verify of 15 drafts, or 16 sequences' tokens) run as two lanes of the 8-slot
design: the GEMV kernels take both lanes (``gemv.render(lanes=)``), the helper converts an input strip's two halves of
slots into each lane's panels (x panels [core half][chunk][lane][half a chunk's], sum panels [chunk][lane], its 16-k sums
[lane][strip]), and the row epilogues run per lane on yt [lane][g][slot 8][r 8]. A K group holds 2048 k (``max_k_of``:
two lanes' panels of 2048 k, 36.9 KB, in the helper's memory). Dense designs of plain features only (no MoE, post norms,
rotations, states, row groups, gather tables, half chunks); the residual lives in the memtile (below). The main core's
tile loop is software-pipelined (``tiles16``): the helper's command for tile i + 1 goes out before tile i's collect (two
A objects held, three in L1), so the helper's half of the next tile runs during the collect; the helper sums a row
tile's partial rows over its chunks into one of two accumulators by the row tile's parity (``hacc``), which the main
core adds at the row tile's end.

Row windows (16 slots): a phase of several K groups carries each row tile's partial rows (a window [g 2][slot 16][r 8]
fp32, ``WIN_FLOATS``: tiles of up to 16 rows, the rows past the tile's zeroed) from group to group through its memtile
(``M_WIN``). A group that is not the last copies a row tile's rows into one of the main core's two window-out buffers
(its own locks) and skips the epilogue; their BDs stream them out on its MM2S 1 into the memtile's rows buffer [row
tile][window] (``ROWS_AT``). A group that is not the first adds the earlier groups' rows from one of the helper's two
window-in buffers, which the memtile fills from that buffer on the helper's S2MM 0 (the main core takes their locks as
its south neighbour's): the helper runs no code for them. The host's memtile tasks run both streams per group
(``win_tasks``), ordered by a memtile lock (``ML_DONE``); every group is normed (its norm weights), its 1 / rms and
scaling at the last one.

The residual (16 slots) stays in the memtile across a step, [slot 16][H / 8] fp32 (``res_at``): the step's F_LOADR objects
carry it in (``phases.loadr16``: the helper copies each one's 4 windows into the main core's window-out buffers, the
memtile's ``loadr_task`` writes them), and a residual phase's windows are the residual's own rows, read and written back
in place by every group (a row tile's 16 rows from R t on: overlapping windows rewrite in order what they read); its
last group then stages the updated rows as F_EMITR's outputs (bf16 per slot).

Shared A objects (``a_bcast``): a fill on column c's A stream with a pair's packet id reaches the memtile of column c
and of the pair's other column, whose cores consume the objects as if their own shim had read them: one read of DDR
serves both. A stream's shim -> memtile segment is packet-switched for it (so that a memtile input takes two sources),
the memtile's A channel pinned (``A_MT``); past the memtiles nothing changes, and every other fill stays on its column
(the stream's own id). Two sources keep no order between them: a shared fill follows a sync that drained what the
columns' objects before it fed, the columns' next fills wait for it (``Sequence.wait_fills``): the flows never meet,
which the router cannot see (it refuses flows that share receivers: ``--allow-deadlock-prone-routing``). On a shim's
switch the packet flows through it take arbiters and msels from 0 up (5 arbiters where several pass), so the MoE control
route's msel stays above them (``moe.route.check_route`` refuses a configuration where a stream uses its arbiter and
msel: that stream's words would reach the shim's TileControl).

Broadcast inputs (``bcast``): a phase's [metadata object | x] are the same bytes for every column, and the cores of a column
take the same objects, so one shim (``BC_COL``) reads them once for all (a fill with the packet id ``BC_ID``): a packet flow to
every column's X consumers, on the channels the X objects of a column (residual slices, a model core's objects) reach from their
memtile, packet-switched past it too. Their flows share receivers, which the router refuses (arbiters held across
switchboxes): they never overlap here, each broadcast comes after a sync on the drains of what ran before. Only a step's first
phase comes after local objects with no drains in between: its inputs stay per column (``ModelOverlay._inputs``).

Rotated inputs (``rot``: a PARO checkpoint's linears, ``artlite.paro``): a linear's input x is rotated per group of 128
channels (``paro.TanForm``: its storage order is the tiles' K order) before the GEMV, and each column rotates only what
it owns, once: no column rotates a whole input. The rotations run on the helper, the main core's commands (K_PSQ,
K_ROTE, K_ROTX, K_HROT: the main core's program memory), in the main core's GEMV scratch, idle then (``kmath.rotate``: u
fp32 [128][slot 4] and its two bf16 copies, 6 KB; ``rrun``; a design of 8 slots: per half of 4 slots, half 1 first),
their objects (``paro.TanForm.objects``, a norm's weight folded in: two groups per A object, ``protocol.rot_objects``)
on the column's A stream after the phase's tiles, counted in M_NT (the other cores skip them as tiles; M_NRA of them). A
design whose normed inputs are all rotated copies (qwen35's: the LM head's an identity copy over the output norm) has no
norm-object input path (``norm_objs``):

- F_ROTE: the residual goes out (F_EMITR) as M_NRC rotated copies of the column's slice (H / 8 values: whole groups),
  each after the copy's partial sums object (the slice's squares, fp32 exact, [slot 4][8 lanes]; 8 slots: two, slots
  0 .. 3's and 4 .. 7's, the helper's residual rows ``hres``); the consumers' inputs
  (F_PSQ) start with the 8 columns' partial sums (an X object: their 1 / rms, ``psq``), their x is rotated, normed but
  for 1 / rms, which scales their rows (as F_NORM's), no norm-weight objects;
- F_ROTX: a rotation phase (no tiles): each column's slice of an input (its X objects: o of its heads, its rows of [gate
  SP | up SP] per k block with F_RACT, which rotates act(bf16(gate)) up) rotated and out (``rotx``).

A rotated copy goes out as a phase's outputs do, C objects (j, slot) of 64 values (staged: S_ESRC 6). The rounds cost no
time of a step (a build without them, ``ablate`` "rot", runs as long): they run while the A stream fills the memtile.

A rotated post design (``rot`` and ``post``: a PARO Gemma, whose residual slices are no whole groups) has R phases instead
of headers (``protocol.RPOST``, ``gemma4.paro_steps``): F_ROTX phases whose slice is [v | r] of a post-norm update's
region (each column holds its contiguous groups and its own metadata), rotated n = (r + v w_post / rms(v)) scale; an
update's first R phase reads the producer's partial sums object (1 / rms(v), kept) and updates the residual slice exactly
before its first group (``wpupd``: w_post of the slice in its first rotation object's spare bytes, res out as the next
update's r), each emits its copy's partial sums of res^2 (emit src 7) for its F_PSQ consumer. Its inputs of the hidden are
half regions; proj's K 256 row-group tiles (``rg``: G 4 in a dense design), its input the 64-slot pgate output read as
the slots' 32 channels (F_RSLOT).

Paged formats (``paged``: a model whose formats' kernels do not fit the cores together): their kernels are code pages
(``paging``, the memtile transport): per column the main and helper cores request a format's page for their half
before a tile of it (``gemv.render(paged=)``) from a store in their memtile (``PG_*``: its channel, BDs, bytes, or a store
per core half: ``pg_split``; the pager's state words and wake lock on both cores), which ``page_store`` links and the device
loads before a dispatch
whenever it is stale (``artlite.overlay.OverlayDevice.set_prologue``: first, then after another hardware context ran or
the NPU may have powered down).
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from aie.dialects._aie_enum_gen import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern as TAP
from aie.ir import Module
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
    Flow,
    Kernel,
    Lock,
    ObjectFifo,
    Packet,
    Port,
    Program,
    Release,
    Runtime,
    TileDma,
    Transport,
    Worker,
)
from aie.iron.controlflow import forever_, range_
from aie.iron.dataflow.objectfifo import ObjectFifoLink
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from .. import txn
from ..formats import FORMATS, TAB, TAB_BYTES, slot
from ..formats.common import table_copies
from ..moe import route as moe_k
from ..operators import kmath, paging, templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.design import COLS, linear_tap, packet_flow
from ..operators.kernel_source import kernel_prefix
from ..operators.l1_layout import pin_l1_buffers, walk_pools
from ..operators.util import Attr, regions
from ..operators.words import Kind
from . import gemv, protocol
from .image import SPLIT_ROWS, TileImage
from .protocol import (
    A_MT,
    AB_ID,
    AID,
    BC_COL,
    BC_ID,
    C_LEN,
    CMD_WORDS,
    EGRP,
    F_RESID,
    HC,
    HC_STATE,
    INK,
    INK_BANKS,
    INK_STATE,
    INK_STATES,
    M_FLAGS,
    M_ITEM,
    M_WIN,
    MAX_K,
    META,
    MOE,
    MOE8_STATE,
    MOE_STATE,
    NBLK,
    NORM_K,
    PG_BD,
    PG_CH,
    PG_PAGE_ID,
    PG_REQ_ID,
    PG_STATE,
    PG_STORE,
    PG_STORE_BYTES,
    PG_WAKE,
    PHASE,
    POST_K,
    POST_STATE,
    PT_STATE,
    QT_STATE,
    ROT_STATE,
    RPOST,
    S_NASKIP,
    S_NCF,
    S_NE,
    S_NEGA,
    S_NEGRP,
    S_NETL,
    S_NGA,
    S_NHA,
    S_NHA8,
    S_NHC,
    S_NHI,
    S_NHM,
    S_NIN,
    S_NINK,
    S_NIQB,
    S_NLS,
    S_NM,
    S_NNO,
    S_NPART,
    S_NPQ,
    S_NPS,
    S_NQGU,
    S_NR,
    S_NRA,
    S_NRP,
    S_NRX,
    S_NSKIP,
    S_NSUB,
    S_NSUBC,
    S_NT,
    S_NT1,
    S_NTM1,
    S_NWP,
    S_NXN,
    S_NXP,
    S_NXS1,
    S_WORDS,
    S_WORDS_HC,
    S_WORDS_MOE8,
    S_WORDS_ROT,
    SLOTS,
    STATE,
    STATES_STATE,
    TOK_STATE,
    TOKEN,
    W_HEAD,
    W_IN,
    W_OUT,
    W_RES,
    WIN_STATE,
    WINS,
    X_CH,
    XB,
    XC_ID,
    XID,
    XMETA,
    XPAY,
    max_k_of,
)
from .qsa import kernel_consts as qsa_kernel_consts

_SRC = templating.load("artlite/decode/design.cc.jinja")  # (the main and helper cores' kernels)

WS8_AT = 0x4000  # (8 slots) the main core's workspace (region 1 on; then the sum panels)
# (16 slots) row windows: a window's floats (a row tile of R <= 16 rows: each lane's [g 2][slot 8][r 8]), the locks of the
# main core's window-out buffers and of the helper's window-in buffers (empty, full; their own ids, the main core's for
# the helper's: its south neighbour's, base 0), the memtile channels of the two streams, the rows buffer's address there
WIN_FLOATS = 2 * 128
L_WE, L_WF = 13, 14
WIN_MT_IN, WIN_MT_OUT = 2, 3  # (memtile S2MM 2: windows from the main core; MM2S 3: windows to the helper)
ROWS_AT = 0x20000
# (16 slots) the memtile lock of the rows buffer's tasks (``win_tasks``): a group's windows written (its window-out task
# releases it, the next group's window-in task acquires it)
ML_DONE = 63
# (16 slots) the memtile lock of the residual's writers (``loadr_task``, a residual phase's last group: release) and the
# next one's first access (acquire), one at a time: initially 1, each step's F_LOADR task takes it first
ML_RES = 62


def rows_bytes(image: TileImage) -> int:
    """(16 slots) The memtile's rows buffer of a design for ``image`` (``DecodeOverlayOperator(rows_bytes=)``): a window per
    row tile of its layers' widest region (module docstring "Row windows (16 slots)")."""
    return max((r.n_rt for r in image.regions if r.layer >= 0), default=0) * 4 * WIN_FLOATS

# (8 slots) the main core's activation table (SiLU's, GELU's), its two copies in regions 0, 3 of the helper's memory: the
# room of a second X object (``ACT8_PAGED``: the second one under the pager's state, a paged design without gather tables)
ACT8_AT = (0x0800, 0xF9C0)
ACT8_PAGED = (0x0800, 0xF980)
# (8 slots with gather tables: ``l1_8``) the main core's table copies in regions 1 (its workspace after it) and 3, the
# helper's in regions 0 and 3 (its scratch is in the core south of it)
TAB8 = ((0x74000, 0x7F780), (0x70400, 0x7F780))
# (an MoE design of qtails, Inkling's: ``_pins``) the main core's table copies at the start of region 2 and in region 3,
# its workspace and sum panels between them, its A objects in regions 0 and 1: the DMA writing the next tile meets
# neither the tables nor the tile the GEMV reads, which with its tables and sum panels takes three regions
TAB_PIN = ((0x78000, 0x7F780), TAB[1])
STACK8 = (1536, 1024)  # (8 slots with gather tables) the main and helper cores' stacks (their deepest calls, pages included)
# paged formats whose pages a memtile channel's free BDs hold: one channel for both core halves next to a dense design of 4
# slots (BDs 4 .. 23, two per format), a channel per core half in a design of 8 (BDs 10 .. 23, 34 .. 47)
PG_ONE_CHANNEL, PG_SPLIT = 10, 14
MT_BYTES = 0x80000  # a memtile's bytes
A_WALK = 63  # (``a_walk``) the A FIFO's objects at most: its locks' largest value
QSA_STORE_PAGES = 3  # (``pg_store``) the helpers' page store's room for QSA's five pages, in pages of PG_ROOM
PG_ROOM = 3968  # (bytes) a page's code at most: a design of 8 slots leaves its main core ~3920 B past the resident code
# (8 slots) the helper's B operands of its 16-k sums ([j][64]: row j ones, ``_hstrip``), in the core south of it
# (``HS8_ROW``): its own memory has no room left for them as static data
ONEHOT = (np.arange(64)[None, :] // 8 == np.arange(8)[:, None]).astype(np.int8).reshape(-1)
BLEND_OBJECTS = 4  # (states) a blend matrix's A objects (``protocol.F_BLEND``: the column's 288 rows of 64, 72 each)
ROT_GROUP, ROT_OBJ = 128, 3328  # (rot) a rotation group's channels; a group's rotation object (``paro.TanForm.objects``)
# (rot and post: an R phase's A object, ``gemma4.image``) w_post of its two groups (bf16), in its first one also w_post of
# the column's residual slice (896 at most) and the per-layer projection norm's weights of the column (pli: PLW's), past
# the groups' rotation objects
RWP_AT = 2 * ROT_OBJ
RWS_AT = RWP_AT + 4 * ROT_GROUP
RPL_AT = RWS_AT + 2 * 896


def _worker(fn: Callable[..., None], args: dict[str, object], **kw: object) -> Worker:
    """A Worker whose function takes its arguments by name: ``args`` in order (the order places the buffers)."""
    names = tuple(args)
    return Worker(lambda *a: fn(**dict(zip(names, a, strict=True))), list(args.values()), **kw)


class DecodeOverlayOperator(ArtcOperator):
    """The shared decode overlay design (module docstring): the main and helper cores of every column. ``hidden``: the
    model's hidden size (the norm length, the residual slices; one of part of a K chunk: the phases reading it take
    whole chunks of zero-padded weights, their inputs' padding k zero, which the helper's norm squares, or with ``tails``
    inputs of the hidden size); ``rows``: {tile format: rows per tile} of the formats
    the phases use; ``tile_bytes``: the A object size; ``nsb``: super-blocks per tile (its K chunk). The runtime
    sequence (W, ACT, OUT) is a probe that issues one task per stream (``check_endpoints``; never dispatched): the
    host runs the design with transactions.

    A model's subclass sets ``PREFIX`` (kernel and object names), ``msg`` / ``relay`` (the main core's M / R streams)
    and adds its cores: ``_extra_src`` (their kernel source), ``_extra_workers`` (their workers and D streams)."""

    PREFIX = "ovd"
    # (a GEMV dispatcher of core half H, ``gemv``'s ``{p}_mmv<H>``, calls its pages' entries ``{p}_pgf<H>_<format>``
    # through pointers: they are on its stack)
    INDIRECT_CALLS = ((r"_mmv_[0-9a-f]{8}ILi([01])E", r"_pgf\1_"),)
    A_DEPTH, X_DEPTH = 8, 2  # memtile objects of the A and X streams
    # (the A stream's L1 objects: the main core's, 3 in a design of 16 slots, whose tile loop holds two: ``tiles16``;
    # A_FWD, the forward's own depth, differs where a model core holds two of them at once: MLIR-AIE then takes each
    # end's depth at its word instead of its largest acquire + 1)
    A_L1, A_FWD = 2, 2
    STACK, HELPER_STACK = 2048, 2048
    MAIN_ROW, HELPER_ROW = 4, 3
    HS8_ROW = 2  # (8 slots: the core whose memory holds the helper's scratch, its south neighbour: a model core there
    # leaves it room)
    SHM = {1: -0x10000, -1: -0x30000}[MAIN_ROW - HELPER_ROW]  # the main core's memory as the helper sees it
    HSHM = {1: -0x30000, -1: -0x10000}[MAIN_ROW - HELPER_ROW]  # the helper's memory as the main core sees it
    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {"A": (txn.MM2S, 0), "X": (txn.MM2S, 1), "C": (txn.S2MM, 0),
                                                       "D": (txn.S2MM, 1)}
    BD_BASE: ClassVar[dict[str, int]] = {"A": 0, "X": 4, "C": 8, "D": 12}
    msg = relay = False
    # gate: a model's attention whose gates the main core applies (its source: ``{p}_gbegin`` for begin, ``{p}_mgate`` on
    # each skipped X object, ``{p}_mrelay`` for the R objects, R_LEN bf16 elements each: o as fp32, records as bf16)
    gate = False
    R_LEN = C_LEN
    LENDS_WS = False  # (a model core uses the main core's workspace: _Streams.ws, placed on the main core's tile)
    # help_flag: an object of another core whose work the helper shares: the main core's begin commands it (K_HELP:
    # the count at metadata word help_word), then the helper runs ``_help``'s kernel that many times
    help_flag, help_word = 0, 0
    ACC_AT = 0  # (moe) acc's byte offset in ``_acc``'s buffer
    # (moe, 8 slots) the address of slots 4 .. 7's acc in the helper's view (fp32 [slot 4][hidden], a window of 32 past
    # its end): scratch of a model core in the helper's reach that the MoE phases leave idle (the model's)
    ACC8_AT = 0
    GATE_STATE: ClassVar[tuple[Kind, ...]] = ()  # (gate) the state words (``protocol.STATE``'s kinds) the model's gate code adds
    META_KINDS: ClassVar[tuple[Kind, ...]] = ()  # the kinds of X objects (``protocol.XMETA``) the model's cores add to the design's
    INK_PLAIN = False  # (states) the F_INK steps without the conv: cur += the phase's rows (a DSpark drafter's residual)
    COMPACT: ClassVar[tuple[str, ...]] = ()  # formats whose GEMV kernels trade cycles for code (``gemv.render(compact=)``)
    # formats that share a code page where all of them are paged (``pages``: a page and its memtile BDs fewer, no page
    # loads between them)
    PAGE_GROUPS: ClassVar[tuple[tuple[str, ...], ...]] = ()

    def __init__(self, *, hidden: int, rows: dict[str, int], tile_bytes: int = 9280, eps: float = 1e-6, nsb: int = 4,
                 act: str = "silu", post: bool = False, pli: bool = False, packed: bool = False, tok: bool = False,
                 gu_win: bool = False, paged: tuple[str, ...] = (), moe: tuple[int, int] | None = None,
                 max_k: int = MAX_K, win: str = "", slots: int = SLOTS, bcast: bool = False, rows_bytes: int = 0,
                 a_bcast: tuple[tuple[int, int], ...] = (), pairs: bool = False, split: bool = False,
                 tails: bool = False, tail_pairs: bool = False, gating: str = "softmax", shared_gate: bool = True,
                 rot: bool = False, norm_objs: bool = True, rg: bool = False, states: bool = False, units: int = 0,
                 situ: tuple[float, float] = (4.0, 25.0), qtails: bool = False, hc: int = 0, qsa: int = 0,
                 tall: tuple[str, ...] = (), experts: tuple[tuple[str, int], ...] = (), downs: tuple[str, ...] = (),
                 hcu: tuple[str, ...] = ()):
        """act: the gate/up activation ("silu", "gelu": its tanh form, "gelu_erf"; "situ": Inkling's experts' b tanh(g / b)
        sigmoid(g) lb tanh(u / lb), (b, lb) = ``situ``: ``kmath.situ``); post: post-norm residual updates (F_POST, F_VOUT); pli: the
        F_PLI epilogue (gelu(y) times per-layer inputs); packed: the phases' inputs hold the step's slots only
        (``packed_slots``), not 4; tok: token objects (F_TOK: the main cores skip an attention's cache objects by the
        count of its token, M_NASKIP < 0; ``post`` designs have them); gu_win: the gate/up phases' tiles hold other
        than 16 rows (their [8 gate | 8 up] groups cross tiles: a window per slot); paged: formats whose kernels are
        code pages (module docstring); moe: (experts, experts used per token) of the MoE layers' phases (module
        docstring "MoE": the X stream packet-switched, the router's blocks, row-group tiles, the expert's sub-phases, the
        combine; gating: the routing's weights, "softmax" or "sigmoid", ``moe.route``; shared_gate: the shared expert's
        sigmoid gate, S_SG); max_k: the K of a phase's group at most (its x panels in the helper's memory; moe: one more chunk,
        the side chunk); slots: the token slots of a step (``gemv``'s x panels; 8: module docstring "Designs of 8
        slots"); bcast: phase inputs on one broadcast stream (module docstring "Broadcast inputs"); a_bcast: pairs of columns
        (c, d): a fill of column c's A stream with the packet id AB_ID + i (i: the pair's index) reaches both columns'
        memtiles, the same objects in both columns (module docstring "Shared A objects"); pairs: a dense design's blocks
        of plane pairs (B_PAIR: an F32 matrix's [hi, lo] rows, their sums out as fp32; an MoE design has them anyway);
        split: gate / up blocks of two formats (B_SPLIT, ``decode.image.Block.fmt2``: a group's 64 gate rows into the slot's
        window of 64, its up rows times their act(gate) as they come, ``gusplit``; with gu_win, not moe); tails: phases
        of ``decode.image.Region.half`` regions (an input half a chunk short of whole chunks: its last chunk's first half
        of x and sum panels the helper's half too, ``hinput``; the super-block split, not moe); tail_pairs: (with tails)
        their B_PT blocks (row tiles in pairs sharing their tail tile: one chunk less for a pair's second, whose sums
        start from the helper's half of the tail tile, ``collect``); rot: rotated inputs (module docstring "Rotated
        inputs": PARO linears; with ``post``: R phases, a PARO Gemma's), norm_objs: phases normed by norm-weight objects (F_NORM
        inputs; a rotated design whose normed inputs are all rotated copies, the LM head's too, has none, an hc one neither:
        its program memory); rg: a dense design's row-group tiles (``decode.image.Block.G``: a PARO Gemma's proj of K 256; an MoE design
        has them); states: phases whose input is fp32 states (``protocol.F_STATES``: Inkling's; the helper mixes a k
        range's states into the main core's res, ``hsacc``, then builds its panels, ``hspan``; packed designs of 4 slots,
        inputs of at most one norm-weight object); units: (moe) an expert's units of the routing instead of halves
        (``moe.route.render(units=)``: Inkling's; the gate / up sub-phases scaled by the item's gscale, F_WS); qtails:
        phases of ``decode.image.Region.qt`` regions (B_QT blocks: row tiles in tail-last groups sharing a tail tile, run
        as row groups; their input's last chunk the tail's super-blocks repeated, ``hinput``; a states design's, row-group
        tiles of every format); hc: the streams of a hyper-connections residual (``decode.hc``: its phases on fp32 states, a
        states design without Inkling's residual stream step, ``protocol.HC``); qsa: (hc) the dims of QSA's pooled index
        keys (``decode.qsa``: the helper's ``hidx``, on a page of its own after the Engram's); tall: (moe) formats of tiles of
        more than 16 rows that only plain row tiles take (a screened head's plane: no gate / up, no expert down, no row
        groups): the narrow frame reads such a tile's rows as two blocks of 16, where any other format of more than 16
        rows makes the design wide (its gate / up windows of 32 rows and the downs' ``accum``: 1.6 KB of the main core);
        experts: (moe) the formats of the experts whose sub-phases' templates hold one block (a down's of 16 k rows) and
        their roles (1: gate / up, 2: down, 3: both): the pages of those of 16-row tiles collect their tiles (the main core's
        second entry, ``pgx``: code that the resident core has no room for), where the page has room for it
        (``paging.link``'s ``optional``); downs: (moe) every format of the experts' downs: where the pages collect them
        all, a design of 8 slots adds a down tile into acc by its page too (``xacc``); hcu: (hc, 8 slots) the formats of the
        hcu phases' tiles (``decode.hc``'s "hcu_<m>" regions: their pages mix such tiles' rows, ``pgm_pages``; none
        given: every format)."""
        assert slots in (4, 8, 16) and (slots == 4 or not (post or pli or tok)) and (slots <= 8 or not moe), slots
        assert slots != 16 or not (rot or states or split or pairs or tails or qtails or rg or units), \
            "designs of 16 slots: dense, plain features (``decode.design``'s \"Designs of 16 slots\")"
        assert not rot or (post or hidden // COLS % ROT_GROUP == 0), \
            "rotated inputs: residual slices of whole rotation groups (a post design's: R phases)"
        # (a ``post`` design has TOK_STATE's words too: S_NAS is always declared)
        states = states or bool(hc)
        self.hc, self.ink = hc, states and not hc  # (ink: Inkling's residual stream, F_INK / F_BLEND, the helper's ist)
        assert bool(qsa) == bool(hc) and qsa % 64 == 0 and (not states or bool(paged)), (qsa, hc, paged)  # (hc: Qwen4's,
        # with QSA; hc and Inkling's residual stream: their helper work in pages, ``hc_page``, ``ink_page``)
        self.qsa = qsa
        # (the state words' kinds the design enables: the kernels' ``{p}_st``)
        self.state_kinds = (*([POST_STATE] if post else []), *([TOK_STATE] if tok or post else []),
                            *([MOE_STATE] if moe else []), *([MOE8_STATE] if moe and slots == 8 else []),
                            *(self.GATE_STATE if self.gate else ()),
                            *([ROT_STATE] if rot else []), *([PT_STATE] if tails else []), *([QT_STATE] if qtails else []),
                            *([STATES_STATE] if states else []), *([INK_STATE] if self.ink else []),
                            *([HC_STATE] if hc else []), *([WIN_STATE] if slots == 16 else []))
        STATE.together(*self.state_kinds)
        self.rot = rot
        assert not states or (((packed and slots == 4) or (hc and moe and slots in (4, 8))) and not (post or rot or tails)), \
            "states: packed designs of 4 slots (hc: MoE designs of 4 or 8 slots, its state objects always of 4)"
        self.states = states
        assert norm_objs or rot or hc, "norm_objs: rotated and hc designs only"
        assert not (hc and slots == 16), "hc: designs of up to 8 slots"
        self.norm_objs = norm_objs
        # (the design's words and flags: each name and bit once; a rotated post design's R phases: RPOST)
        XMETA.consts(PHASE, TOKEN, MOE, *self.META_KINDS, *([RPOST] if rot and post else []),
                     *([INK, EGRP] if self.ink else []), *([HC] if hc else []))
        self.slots, self.bcast = slots, bcast
        assert not (bcast and moe) and (slots >= 8 or not bcast), "bcast: designs of 8 slots (placed: ``pin_l1_buffers``)"
        self.lanes, self.ls = (2, 8) if slots == 16 else (1, slots)  # (16 slots: two lanes of 8, ``gemv.render(lanes=)``)
        assert rows_bytes % (4 * WIN_FLOATS) == 0 and (slots == 16 or not rows_bytes) and ROWS_AT + rows_bytes <= 0x70000
        self.rows_bytes = rows_bytes  # (16 slots: the memtile's rows buffer of the row windows, module docstring)
        # (16 slots: the residual in the memtile after it, [slot 16][H / 8] fp32 and a row tile's overreach)
        self.res_at, self.res_bytes = ROWS_AT + rows_bytes, (16 * 4 * hidden // COLS + 64 if slots == 16 else 0)
        assert self.res_at + self.res_bytes <= 0x70000
        if bcast:
            self.PACKET, self.AIECC_FLAGS = {"X": XID}, ("--allow-deadlock-prone-routing",)  # (module docstring)
        self.obj_k = XPAY // (2 * slots)  # (k of an input object)
        self.nx_per_norm = NORM_K // self.obj_k  # (input objects per norm-weight object)
        self.chunk = gemv.Chunk(nsb, self.ls)  # (a lane's)
        self.moe = moe is not None
        assert not qtails or (states and not gu_win), \
            "qtails: states designs (the longer state: QT_STATE); a tail group's gate / up rows are whole windows"
        self.qtails = qtails
        self.pin = bool(qtails and moe)  # (the main core's L1 pinned: ``TAB_PIN``, ``_pins``)
        self.rg = rg or self.moe or qtails  # (row-group tiles; qtails: a group's tail tile, its yt blocks)
        self.pairs = pairs
        self.experts, self.top = moe or (0, 0)
        assert max_k % self.chunk.k == 0 and max_k <= max_k_of(slots), (max_k, slots)
        self.max_k = max_k
        self.max_g = max_k // self.chunk.k + int(self.moe)  # K chunks of a phase's group (moe: and the side chunk)
        # (a column's residual slice in whole C objects: bf16, or fp32 in a states design, ``protocol.F_STATES``)
        assert hidden % (COLS * C_LEN // (2 if states else 1)) == 0 and (hidden <= max_k or slots == 16)
        assert not moe or not (post or pli) and act in ("silu", "situ") and nsb == 4
        self.gating, self.shared_gate = gating, shared_gate
        assert not units or (moe and qtails), "units: an MoE design's of qtails (Inkling's)"
        self.units, self.situ = units, situ
        assert all(gemv.tile_rows_of(f, tile_bytes, nsb) == r for f, r in rows.items()), rows
        assert all(gemv.supported(f, nsb, self.ls) for f in rows), (rows, slots)  # (16 slots: lanes of 8)
        assert act in ("silu", "gelu", "gelu_erf", "situ") and (not pli or act == "gelu") and (act != "situ" or (qtails and moe))
        assert not post or packed, "post: packed designs"
        self.hidden, self.rows, self.tile_bytes, self.eps = hidden, dict(sorted(rows.items())), tile_bytes, eps
        self.act, self.post, self.pli, self.packed, self.tok, self.gu_win = act, post, pli, packed, tok or post, gu_win
        self.paged = tuple(sorted(paged))
        assert set(self.paged) <= set(rows), (paged, rows)
        # (the code pages of the paged formats in page-id order: a group of PAGE_GROUPS whose formats are all paged
        # shares one page, and every other format gets a separate page)
        groups = [tuple(sorted(g)) for g in self.PAGE_GROUPS if set(g) <= set(self.paged)]
        self.pages = tuple(sorted(groups + [(f,) for f in self.paged if not any(f in g for g in groups)]))
        # (the formats with a gather table: one table slot per core, TAB; a resident format's table resident, else every
        # one in its format's page)
        self.tables = [f for f in self.rows if slot(f).mmv_table(f) is not None]
        # (the tables' copies per core half)
        assert slots != 16 or not self.tables, "designs of 16 slots: formats without gather tables"
        self.tab = TAB8 if slots == 8 and self.tables else TAB_PIN if self.pin else TAB
        self.stacks = STACK8 if slots == 8 and self.tables else (self.STACK, self.HELPER_STACK)  # (main, helper)
        assert len([f for f in self.tables if f not in self.paged]) <= 1 and \
            (set(self.tables) <= set(self.paged) or len(self.tables) == 1), (self.tables, self.paged)
        assert not any(set(g) & set(self.tables) for g in self.pages if len(g) > 1), self.pages  # (a page's table slot)
        assert not split or (gu_win and moe is None), "split gate / up blocks: dense designs with the gate / up windows"
        self.split = split
        self.rowsplit = sorted(f for f in rows if gemv.row_split(f, nsb))
        # (the x panels as [core half][chunk]: the two cores' panels of a tile in different L1 regions of the helper's
        # memory, not one chunk's 128 panels in a row: their reads at once conflict; a 512-k input strip is a half)
        self.xh = nsb == 4 and not self.rowsplit and not (post and not rot)  # (a rotated post design: no headers)
        self.tails, self.tail_pairs = tails, tail_pairs
        assert not tails or (self.xh and moe is None), "tails: dense designs of the super-block split"
        assert not tail_pairs or tails, "tail_pairs: designs with tails"
        assert not tall or (moe and not qtails and all(16 < rows[f] <= 32 for f in tall)), tall
        self.wide = any(r > 16 for f, r in rows.items() if f not in tall)  # (tiles of more than 16 rows: not tall ones)
        self.tall = () if self.wide else tuple(sorted(tall))  # (a wide frame reads them anyway)
        # (the expert formats whose pages collect their tiles: narrow designs' paged formats of 16-row tiles, a page each)
        self.xpages = tuple(sorted((f, role) for f, role in experts
                                   if moe and slots in (4, 8) and not (self.wide or qtails or rot)
                                   and rows[f] == 16 and (f,) in self.pages))
        # (8 slots: the down formats whose pages add a down tile into acc, ``xacc``: the main core's third entry, the
        # helper's second; every down format's page collects its tiles, so the resident cores hold no acc code)
        xdowns = {f for f, role in self.xpages if role & 2}
        self.xacc = tuple(sorted(xdowns)) if slots == 8 and downs and set(downs) <= xdowns else ()
        assert set(hcu) <= set(paged), (hcu, paged)
        self.hcu = tuple(sorted(hcu))
        self.yt = (128 if self.wide else 64) * slots // 4  # (floats of a row tile's outputs)
        # (floats of the helper's partial rows: [g][slot][r] of its row groups of a tile in the super-block split, 4 at 4
        # slots, the formats' at 8, or half a row-split's)
        wide_r = max([r for f, r in rows.items() if r > 16 and f not in self.rowsplit], default=0)
        self.yn = self.lanes * ((8 * self.ls * (4 if slots == 4 else -(-wide_r // 8))) if wide_r else gemv.y_floats(self.ls))
        self.yb = self.yt  # (floats of a tile's row block: 16 rows [g 2][slot][r], 32 rows [g 4][slot][r])
        if self.rg:  # (row groups: a tile's 4 blocks, the helper's two; an MoE design's tiles of more than 16 rows: blocks of
            # 32 rows, their gate / up rows through the windows, ``gu_win``; 8 slots: blocks of 16 rows [g 2][slot 8][r 8])
            assert self.moe or not self.wide, "row groups: tiles of 16 rows at most (an MoE design's: windows)"
            assert slots == 4 or not (self.wide or qtails), "row groups of 8 slots: narrow designs"
            self.yb = (128 if self.wide else 64) * slots // 4
            self.yt, self.yn = 4 * self.yb, 2 * self.yb
            if qtails:  # (B_G8 tiles: 8 row groups, the helper's 4)
                self.yt, self.yn = 8 * self.yb, 4 * self.yb
            self.gu_win = self.gu_win or self.wide
        if self.moe:
            self.PACKET, self.BD_COUNT = {"X": XID}, {"A": 3}  # (shim BD 3: the experts' tasks, ``moe``)
        self.a_bcast = a_bcast
        if a_bcast:
            self.PACKET, self.AIECC_FLAGS = getattr(self, "PACKET", {}) | {"A": AID}, ("--allow-deadlock-prone-routing",)
        if self.a_walk:
            self.A_DEPTH = self.a_depth()
        self.win = win  # (a stats build: the event window of a region, WINS)
        self.ablate: tuple[str, ...] = ()  # (a timing build: work compiled out, results wrong; "strip": the input strips,
        # "rot": the rotations' rounds)
        self.h8 = hidden // COLS
        # (moe) the combine's objects per slot: halves of the residual slice (8 columns' fp32 partials within XPAY), or
        # thirds (Inkling's slice of 288)
        self.cparts = 2 if self.h8 % 256 == 0 else 3
        assert not moe or self.h8 % (32 * self.cparts) == 0, self.h8
        # (fp32 per slot: the window adds reach 32 past a row's 16-aligned base, 16 past the row's end; 8 slots with gather
        # tables: just that, ``l1_8``)
        self.res_pitch = -(-(self.h8 + (16 if slots == 8 and self.tables else 32)) // 16) * 16
        self.res_slots = 0 if slots == 16 else min(slots, 4)  # (the slots of the residual in the main core's workspace;
        # the others' in hres; 16 slots: in the memtile)
        if hc and slots == 8:  # (the main core's program memory, which its format pages need: the cores' control code
            # with loops without duplicated headers, 816 B less (the kernels are compiled apart and keep their schedules);
            # Q6_K's compact kernels, 544 B less of its page, ~7% more cycles on the few Q6_K tiles (the streams' ups);
            # Q5_K's qh masks loop compact, 144 B less, ~6 cycles more a call)
            self.AIECC_FLAGS = (*self.AIECC_FLAGS, "--Xopt=--rotation-max-header-size=0")
            self.COMPACT = (*self.COMPACT, "Q6_K", "Q5_K.qh")
        super().__init__()

    @property
    def a_walk(self) -> bool:
        """Whether the A stream's memtile FIFO is one buffer that a BD a side walks (``a_depth``): every design but one of
        16 slots, whose memtile holds its rows buffer and residual (a FIFO of ``A_DEPTH`` objects, a BD each)."""
        return self.slots != 16

    @property
    def mt_top(self) -> int:
        """The memtile's first byte past the room of its FIFOs: its page stores' start (without: the memtile's end)."""
        return self.pg_store[1] if self.paged else MT_BYTES

    def a_depth(self) -> int:
        """(``a_walk``) The objects of the A stream's memtile FIFO: as many tiles as the memtile holds below ``mt_top``
        beside the X FIFO, ``A_WALK`` at most. Between phases the main cores take no weights for a while (a GDN or an
        attention core's step, a mixer's or a layer's round trips through DDR), and the shim streams the next phases'
        tiles into this FIFO meanwhile: Qwen4-35B-A3B's step at 1K 51.19 -> 49.60 ms with 44 objects instead of the 11
        that a BD per object left it (32 objects: 49.56)."""
        return min(A_WALK, (self.mt_top - self.X_DEPTH * XB - 1024) // self.tile_bytes)

    @property
    def plan_h(self) -> bool:
        """(moe) The expert object's plan in the helper's memory (``l1_8``: 8 slots with gather tables, the main core's
        room), else in the workspace: only the helper reads and writes it (``hexpert``)."""
        return bool(self.moe) and self.slots == 8 and bool(self.tables)

    @property
    def plan_bytes(self) -> int:
        """(moe) The expert object's plan (``moe_k.plan_layout``)."""
        return 4 * moe_k.plan_layout(self.units, self.slots)[2]

    @property
    def x_l1_depth(self) -> int:
        """The main core's X objects: two in a design of 8 slots (the next object comes in while the helper converts this
        one's strips), one with gather tables (``l1_8``: their room) or of 16 slots (the room of its third A object:
        ``tiles16``); two in a states design (its fp32 state objects: the next one's 4.3 KB come in while the helper
        mixes this one, ``hsacc``)."""
        return 2 if (self.slots == 8 and not self.tables) or self.states else 1

    @property
    def sig8(self) -> bool:
        """(hc) The helper's sigmoids of an hcu (its mix, ``htmix``, and the silu of its states, ``hcu8``) through the
        sigmoid's table (``kmath.act_vec``: ~40 cycles a 32-lane call, the fp32 sigmoid's ~240; ~1.5e-5 absolute error on
        average, 1.2e-4 at most), its two copies in the helper's memory (``l1_8``): 8 slots with gather tables."""
        return bool(self.hc) and self.slots == 8 and bool(self.tables)

    def l1_8(self) -> dict[str, int]:
        """(8 slots with gather tables) The pinned buffers (local addresses) of the main core (``m_*``): A object 0 and the
        X object in region 0 after its stack, table copy 0 at region 1's start, the workspace (its scratch in region 2) and
        the sum panels after it, A object 1 (a states design's second X object after it) and table copy 1 in region 3; of
        the helper (``h_*``): table copy 0 after its stack, the x panels, slots 4 .. 7's residual (``hres``), its partial
        rows (one object), the activation table (one copy, the main core gathers it twice), ``hst`` and (moe) the expert
        object's plan (``plan_h``), (hc) the sigmoid's table copy 0 (``sig8``), its copy 1 and table copy 1 at region 3's
        end (its scratch is in the core south of it: ``HS8_ROW``). The rest (statics,
        C and command objects) goes into the gaps: no room is left for a second X object in other designs or for a
        second table copy (``x_l1_depth``, ``act8_addresses``)."""
        W, (mt, ht) = self.workspace(), self.tab

        def up(n: int) -> int:
            return -(-n // 64) * 64

        out = {"m_a0": self.stacks[0], "m_ws": mt[0] - 0x70000 + TAB_BYTES}
        out["m_x0"] = out["m_a0"] + up(self.tile_bytes)
        out["m_xs"] = out["m_ws"] + W["size"]
        out["m_a1"] = out["m_xs"] + up(self.xs_bytes)
        end = out["m_a1"] + up(self.tile_bytes)
        if self.x_l1_depth == 2:
            out["m_x1"], end = end, end + XB
        assert out["m_x0"] + XB + 4 * 2 * C_LEN <= mt[0] - 0x70000, out  # (and the C and command objects)
        assert 0xC000 <= out["m_a1"] and end <= mt[1] - 0x70000, out
        assert ht[0] - 0x70000 >= self.stacks[1], (ht, self.stacks)
        out["h_xp"] = ht[0] - 0x70000 + TAB_BYTES
        out["h_hres"] = out["h_xp"] + up(self.xp_bytes)
        out["h_res"] = out["h_hres"] + up(self.hres_bytes)
        out["h_act"] = out["h_res"] + up(4 * self.yn)
        out["h_hst"] = out["h_act"] + up(4 * kmath.TABLES[self.act].table_words().size)
        end = out["h_hst"] + 64
        if self.plan_h:
            out["h_plan"], end = end, end + self.plan_bytes
        top = ht[1] - 0x70000
        if self.sig8:  # (two copies in two 16 KB regions, as a gather reads them)
            sig = up(4 * kmath.SIGMOID.table_words().size)
            out["h_sig0"], end, top = end, end + sig, top - sig
            out["h_sig1"] = top
            assert out["h_sig0"] // 0x4000 != top // 0x4000, out
        assert end <= top, out
        return out

    def act8_addresses(self) -> list[int]:
        """(8 slots) The activation table's two copies as the main core reads them in the helper's memory (at
        0x40000), with gather tables its one copy twice (``l1_8``)."""
        if self.slots == 4:
            return [0, 0]
        return [0x40000 + self.l1_8()["h_act"]] * 2 if self.tables else [0x40000 + a for a in self._act8_at()]

    def _act8_at(self) -> tuple[int, int]:
        """(8 slots, no gather tables) The activation table's copies in the helper's memory."""
        return ACT8_PAGED if self.paged else ACT8_AT

    def res8_addresses(self) -> list[int]:
        """(8 slots with gather tables) The helper's partial rows (its one RES object, ``l1_8``) as the main core and the
        helper read them (the xacc pages read a down tile's blocks there, ``xacc``); else none."""
        if self.slots != 8 or not self.tables:
            return []
        return [0x40000 + self.l1_8()["h_res"], 0x70000 + self.l1_8()["h_res"]]

    @property
    def xp_bytes(self) -> int:
        """The x panels of a K group (in the helper's memory; 16 slots: each lane's)."""
        return self.lanes * self.max_g * self.chunk.xp

    @property
    def xs_bytes(self) -> int:
        """The sum panels of a K group (in the main core's memory; 16 slots: each lane's)."""
        return self.lanes * self.max_g * self.chunk.xs

    @property
    def hs_bytes(self) -> int:
        """The helper's scratch: its GEMV scratch and a K group's 16-k sums (fp32: 8 slots' 2 MAX_K bytes; 16 slots: two
        lanes' of 2048, as much as 8 slots', which the GDN core of 8 shares)."""
        return max(gemv.scr_bytes(self.ls), MAX_K * self.ls // 4)

    @property
    def hres_bytes(self) -> int:
        """(8 slots) The residual of slots 4 .. 7 (fp32, in the helper's memory: ``hres``)."""
        return 0 if self.slots == 16 else 4 * (self.slots - self.res_slots) * self.res_pitch  # (16 slots: the memtile's)

    @property
    def st_words(self) -> int:
        """The main core's state words (``protocol.STATE``): a longer state for the kinds past S_WORDS."""
        if self.moe and self.slots == 8:
            return S_WORDS_MOE8
        return S_WORDS_HC if self.hc else S_WORDS_ROT if self.rot or self.moe or self.states or self.slots == 16 else S_WORDS

    def workspace(self) -> dict[str, int]:
        """Byte offsets of the main core's workspace regions (and "size")."""
        S = self.slots
        sizes = [("st", 4 * self.st_words), ("res", 4 * self.res_slots * self.res_pitch), ("inv", 4 * 8 * S),
                 ("yt", 4 * self.yt), ("stg", 2 * (2 * S + (2 if self.rot and S == 8 else 0)) * C_LEN),  # (rot, 8 slots:
                 # a rotated copy's group after its two partial sums objects, ``rote``)
                 ("gs", 2 * 16 * (max(S, 8) if self.split else S)),
                 ("scr", gemv.scr_bytes(self.ls))]  # (gs: a split design's gate tiles go through 64 floats of it, ``gusplit``)
        if self.post:
            sizes += [("pend", 4 * S * self.res_pitch), ("ivv", 4 * 32)]
        if self.pli:  # ([g 4][slot][r 8] bf16: p, then pli; e; [slot][8] fp32 sums, then the slots' 1 / rms(p) [slot][r 8]
            # bf16 hi | lo; a rotated design's: the column's weights, bf16 hi [32] | lo [32], ``wpupd``)
            sizes += [("pli", 2 * 2 * 4 * S * 8 + 4 * 32 + (128 if self.rot else 0))]
        if self.gu_win:  # (a window of 64 rows per slot for tiles of more than 16 rows or split blocks, else 32)
            sizes += [("gw", 4 * S * (64 if self.wide or self.split else 32))]
        if self.moe:  # (the slots' scales of F_WS ([slot][8] fp32), the hold buffer ([h | h] of a half: [k block][slot][8]
            # bf16; 8 slots: [h]), the routing's C objects (control packets, the expert object's metadata and items), the
            # expert object's plan, unless the helper keeps it: ``plan_h``)
            sizes += [("wsc", 4 * 8 * S), ("hold", 2 * S * self.obj_k), ("rbuf", 2 * C_LEN * moe_k.rbuf_objects(S))]
            sizes += [] if self.plan_h else [("plan", self.plan_bytes)]
        out = regions(sizes)
        assert self.slots >= 8 or MAX_K + 2048 <= self.hs_bytes  # (the 16-k sums of a K group, fp32, and hpstrip's nb
        # in the helper's scratch)
        return out

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (COLS * self.tile_bytes // 2,), bfloat16),
                ArgSpec("in", (COLS * XB // 2,), bfloat16),
                ArgSpec("out", (2 * COLS * C_LEN,), bfloat16)]

    def _extra_src(self, p: str) -> str:
        """The kernel source of the model's cores."""
        return ""

    @property
    def pfx(self) -> str:
        """The placeholder prefix of the kernels (``kernel_source``), under ``PREFIX``."""
        return kernel_prefix(self.PREFIX)

    def get_kernel_src(self) -> str:
        p = self.pfx
        consts = protocol.consts(rpost=self.rot and self.post, ink=self.ink, hc=bool(self.hc))
        fmts = list(self.rows)
        assert not self.xh or self.obj_k * 2 * self.slots // 4 == self.chunk.k
        L, ch = self.lanes, self.chunk
        # (16 slots: the x panels [core half][chunk][lane][half a chunk's], the sum panels [chunk][lane], yt [lane][...])
        src = gemv.render(f"{p}m", fmts, tile_bytes=self.tile_bytes, nsb=ch.nsb, paged=self.paged,
                          pg=self._page_spec() if self.paged else None, rg=self.rg, yb=self.yb, slots=self.ls,
                          tab=self.tab, rg_all=self.qtails, compact=self.COMPACT, pages=self.pages,
                          lanes=(L, ch.xp // 2 if self.xh else ch.xp, ch.xs, self.yn // L) if L > 1 else None,
                          small_stack=self.stacks == STACK8)
        types, members = self._x_payloads(p)
        src += types + protocol.x_object(f"{p}_xo", members) + "\n"
        # (before the model's cores' source: their gate code reads the main core's words, ``gate``)
        src += ("// The main core's state words (``protocol.STATE``): the common words and those of the kinds the design\n"
                "// enables (``DecodeOverlayOperator.state_kinds``), the other kinds' words unnamed; w(): the words as an array\n"
                + STATE.struct(f"{p}_st", *self.state_kinds, words=self.st_words, prefix="S_") + "\n\n")
        src += self._extra_src(p)
        # (the x panels' places in panels, the sum panels' in their slots)
        xp, xs = ch.xp // gemv.PANEL, ch.xs // gemv.xs_slot(self.ls)
        assert xp % 2 == 0 and ch.xs % gemv.xs_slot(self.ls) == 0
        gv = {"NSB": ch.nsb, "XP_CHUNK": L * xp, "XS_CHUNK": L * xs, "XP_LANE": xp // 2 if self.xh else xp, "XS_LANE": xs,
              "XPH": L * self.max_g * xp // 2, "XPHC": L * xp // 2, "Y_FLOATS": gemv.Y_FLOATS}
        return src + _SRC.render(p=p, mp=f"{p}m", w_=Attr(self.workspace()), HS=self.hs_bytes, H=self.hidden, H8=self.h8, SHM=self.SHM,
                                 ACC_AT=self.ACC_AT, ACC8_AT=self.ACC8_AT,
                                 PLAN_AT=0x70000 + self.l1_8()["h_plan"] if self.plan_h else 0, SIG8=self.sig8_addresses(),
                                 WIN=WINS.get(self.win, 0),
                                 RES_PITCH=self.res_pitch, eps=repr(self.eps), ple_eps=repr(self.eps * self.hidden),
                                 META=META, C_LEN=C_LEN, NBLK=NBLK,
                                 SLOTS=self.slots, LANES=L, LS=self.ls, T_LANE=self.max_k // 128 * 64 if L > 1 else 0,
                                 W_IN=W_IN, W_OUT=W_OUT, W_RES=W_RES, L_WE=L_WE, L_WF=L_WF, WIN_FLOATS=WIN_FLOATS,
                                 B_TWO=gemv.B_TWO,
                                 XPAY=XPAY, OBJ_K=self.obj_k, NX_PER_NORM=self.nx_per_norm,
                                 RES_SLOTS=self.res_slots, wide=self.wide, tall=self.tall, gv=Attr(gv),
                                 rows=list(self.rows.items()), fid={n: f.fid for n, f in FORMATS.items()}, xpages=self.xpages, xacc=self.xacc,
                                 rtab=[{FORMATS[f].fid: r for f, r in self.rows.items()}.get(i, 0)
                                       for i in range(max(FORMATS[f].fid for f in self.rows) + 1)],
                                 rowsplit=bool(self.rowsplit), rows_split=self.rowsplit,
                                 helper_y=[(f, gemv.helper_y(f, self.chunk.nsb)) for f in self.rowsplit
                                           if gemv.helper_y(f, self.chunk.nsb)],
                                 YT=self.yt, YB=self.yb, YN=self.yn, act=self.act, post=self.post, pli=self.pli, tok=self.tok,
                                 gu_win=self.gu_win, split=self.split, split_rows=SPLIT_ROWS, POST_K=POST_K, xh=self.xh,
                                 tails=self.tails, tail_pairs=self.tail_pairs, qtails=self.qtails,
                                 keep_sg=self.shared_gate or not self.qtails,  # (B_KEEP: a shared expert's gate)
                                 COLS=COLS, paged=bool(self.paged),
                                 packed=self.packed, MAX_K=MAX_K, ablate=self.ablate, ACT8=self.act8_addresses(),
                                 RES8=self.res8_addresses(),
                                 moe=self.moe, pairs=self.pairs, gate=self.gate, help_flag=self.help_flag, help_word=self.help_word,
                                 rot=self.rot, norm_objs=self.norm_objs, ROT_OBJ=ROT_OBJ, ROT_W=ROT_OBJ - 2 * ROT_GROUP,
                                 rg=self.rg, hdr=self.post and not self.rot, RWP_AT=RWP_AT, RWS_AT=RWS_AT, RPL_AT=RPL_AT,
                                 states=self.states, ink=self.ink, hc=self.hc, qsa=self.qsa, units=self.units,
                                 QSA=Attr(qsa_kernel_consts(self.qsa, self.slots) if self.qsa else {}), HSHM=self.HSHM,
                                 CPARTS=self.cparts,
                                 situ=self.situ,
                                 ink_page=self.ink_page, hc_page=self.hc_page, hcs_page=self.hcs_page,
                                 pgm_pages=self.pgm_pages, pgh_pages=self.pgh_pages, pha_entry=1 + any(set(g) & set(self.xacc) for g in self.pgm_pages),
                                 att_page=self.att_page, pg_pairs=self.pg_pairs, pg_state=0x70000 + PG_STATE, INK_STATES=INK_STATES,
                                 INK_BANKS=INK_BANKS, BLEND_OBJECTS=BLEND_OBJECTS,
                                 paged_pages=[(g, sorted({self.rows[f] for f in g})) for g in self.pages],
                                 ink_plain=self.INK_PLAIN,
                                 **self._moe_vars(p, consts), **consts)

    def _x_payloads(self, p: str) -> tuple[str, tuple[str, ...]]:
        """The X object's payloads of a layout of their own: their types' source, then the X object's members (moe: a
        route object's, ``moe.route``)."""
        if not self.moe:
            return "", ()
        types = moe_k.types(p, experts=self.experts, top=self.top, slots=self.slots, units=self.units, xpay=XPAY)
        return types + "\n", (f"{p}_rp route",)

    def _moe_vars(self, p: str, consts: dict[str, int]) -> dict[str, object]:
        """(moe) The template variables of the MoE paths: the routing's source (``moe.route``; its types:
        ``_x_payloads``), the side chunk, the plan's layout."""
        if not self.moe:
            return {}
        S = self.slots
        iw = moe_k.item_words(S)
        assert S == 4 or iw * moe_k.max_items(S) <= 96 and META + 96 + 2 * META <= moe_k.plan_layout(self.units, S)[0]
        route = moe_k.render(p, consts | {"META": META, "SLOTS": S, "ITEM_WORDS": iw},
                             experts=self.experts, top=self.top, cols=COLS,
                             a_packet=AID if self.a_bcast else None, gating=self.gating, shared_gate=self.shared_gate,
                             units=self.units, shared_exp=bool(self.hc), a_chain=self.a_chain)
        subs, meta, _ = moe_k.plan_layout(self.units, S)
        # (the items' first word in an expert object and its plan: its metadata's M_ITEM, 8 slots: its payload's first;
        # the templates after its metadata, 8 slots: after the items)
        item_at, tpl_at = (M_ITEM, META) if S == 4 else (META, META + 96)
        return {"route": route, "SIDE": self.max_g - 1, "PLAN_SUBS": subs, "ITEM_AT": item_at, "TPL_AT": tpl_at,
                "PLAN_META": meta, "ITEM_WORDS": iw, "route_page": len(self.pages) + 1 if self.route_page else 0}

    @property
    def a_chain(self) -> int:
        """(moe) The columns of a chain whose model cores take its first column's A stream (``moe.route.render``: the
        expert object's M_NTH); 1: every core takes its own column's."""
        return 1

    @property
    def route_page(self) -> bool:
        """(moe) Whether the routing is a page of the helper (after the paged formats' pages: their ids from 1): a rotated
        design's, whose helper holds the rotations (``rote`` ..), a states design's (the mixes, the residual stream), or a
        design of 8 slots' (the experts' accumulators and the strips of 8 slots)."""
        return self.moe and (self.rot or self.states or self.slots == 8) and bool(self.paged)

    @property
    def ink_page(self) -> int:
        """(states) The first of the helper's two pages of the residual stream's work (``pgr_ink``: the step, the partial
        sums, the coefficient sets; then ``pgr_mix``: the blends; their ids after the formats' and the routing's pages), 0:
        none."""
        return len(self.pages) + 1 + int(self.route_page) if self.ink else 0

    @property
    def hc_page(self) -> int:
        """(hc) The helper's page of a combine's work (``hcomb``, ``hinj``, ``hengh``: phases without tiles; its id after
        the formats' and the routing's pages; the Engram's sums and gates the next; QSA's pooled keys, scores, selection
        and the gather's outputs and units the five after, ``pgr_idx``, ``pgr_score``, ``pgr_sel``, ``pgr_gth``,
        ``pgr_gun``), 0: none."""
        return len(self.pages) + 1 + int(self.route_page) if self.hc else 0

    @property
    def hcs_page(self) -> int:
        """(hc, 8 slots) The helper's page of an hcd's state work (``pgr_hcd``, ``pgr_hcoef``) and the next of an hcu's
        (``pgr_hcu``), their ids after QSA's (``hc_page``): its program memory at 8 slots, the slots 4 .. 7 work and the
        GDN core's turns resident; 0: resident (``hsstrip``)."""
        return self.hc_page + 2 + 5 * int(self.qsa > 0) if self.hc and self.slots == 8 and self.paged else 0

    @property
    def model_pages(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The model's pages of the helper (name, entries, the resident kernel that calls them), their ids after the
        design's (``model_page``)."""
        return ()

    @property
    def model_page(self) -> int:
        """The id of the model's first page of the helper (``model_pages``)."""
        return len(self.pages) + 1 + self.helper_pages - len(self.model_pages)

    @property
    def pg_pairs(self) -> bool:
        """Whether ``slots``' B_PAIR blocks (an F32 matrix's: BFP16 tiles) are the BFP16 page's second entry
        (``pgp_bfp16``): an MoE design of 8 slots, its main core's program memory for the experts' epilogues."""
        return self.moe and self.ls == 8 and (self.wide or self.rg) and "BFP16" in self.paged

    @property
    def att_page(self) -> int:
        """The main core's page of the attention's gates (``mgate``'s and ``mrelay``'s work: phases without tiles; its id
        after the formats' pages), 0: resident. An MoE design of 8 slots: its main core's program memory for the experts'
        epilogues."""
        return len(self.pages) + 1 if self.gate and self.moe and self.slots == 8 and self.paged else 0

    @property
    def pgh_pages(self) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots) The main core's format pages whose second entry places an hcu tile's rows into the hold
        buffer's ring (``pgh``, ``cbody``): those of the hcu phases' formats (``hcu``)."""
        if not (self.hc and self.slots == 8 and self.paged):
            return ()
        hcu = set(self.hcu or self.paged)
        return tuple(g for g in self.pages if set(g) & hcu)

    @property
    def pgm_pages(self) -> tuple[tuple[str, ...], ...]:
        """(hc, 8 slots: ``hcs_page``) The helper's format pages whose second entry mixes an hcu's rows (``pgm``, after
        the GEMV's; ``hmix``, K_HTMIX): those of the hcu phases' formats (``hcu``), and with one of them every page of
        the experts' downs (``xacc``: their entry after it, at one index on every page)."""
        if not self.hcs_page:
            return ()
        hcu, xacc = set(self.hcu or self.paged), set(self.xacc)
        out = {g for g in self.pages if set(g) & hcu}
        if any(set(g) & xacc for g in out):
            out |= {g for g in self.pages if set(g) & xacc}
        return tuple(g for g in self.pages if g in out)

    @property
    def helper_pages(self) -> int:
        """(paged formats) The helper's pages past the formats': the routing's (``route_page``), the residual stream's two
        (``ink_page``), a combine's, the Engram's and QSA's five (``hc_page``), at 8 slots an hcd's and an hcu's
        (``hcs_page``), the model's (``model_pages``)."""
        return int(self.route_page) + 2 * int(self.ink) + (2 + 5 * int(self.qsa > 0)) * int(bool(self.hc)) + \
            2 * int(bool(self.hcs_page)) + len(self.model_pages)

    @property
    def pg_split(self) -> bool:
        """Whether each core half's pages have a dedicated memtile channel (``pg_channels``), their BDs in both halves of
        the memtile's BDs alike: a design of 8 slots, an MoE design of more than 4 paged formats."""
        return self.slots >= 8 or (self.moe and len(self.pages) > 4)

    @property
    def pg_channels(self) -> tuple[int, int]:
        """The memtile MM2S channel of each core half's pages: PG_CH (odd: BDs 24-47) for up to 4 paged formats or an MoE
        design, else 4 (even: BDs 0-23; a dense design's memtile channels take BDs 0-3 and 24-39 of them); ``pg_split``: 4
        and 5."""
        if self.pg_split:
            return 4, 5
        ch = PG_CH if len(self.pages) <= 4 or self.moe else 4
        return ch, ch

    @property
    def pg_store(self) -> tuple[int, int, int]:
        """(first BD, store address, bytes) of the page store: PG_BD, PG_STORE, PG_STORE_BYTES for up to 4 paged
        formats; of more, a BD per format and core half up to the channel's last (``pg_channels``' parity: 47 or 23), and
        per format and core half its page's stream (control packets: 1.5 B per byte of code and data, the code at most
        ``PG_ROOM``) plus 6 KB per paged format with a gather table (its two 2 KB copies), and the helpers' pages past
        those (``helper_store_pages``, ``pg_halves``), the store ending at the memtile's end
        (``pg_split``: the first BD of the main cores' pages; the helpers' end at BD 47, their bytes the second half)."""
        n = len(self.pages)
        if n <= 4 and not self.tables and not self.pg_split:
            return PG_BD, PG_STORE, PG_STORE_BYTES
        if not self.pg_split and n > PG_ONE_CHANNEL:
            raise ValueError(f"{n} paged formats: a design of 4 slots holds the pages of {PG_ONE_CHANNEL} (its memtile "
                             f"channel's BDs; a design of 8 slots, a channel per core half: {PG_SPLIT})")
        page, m = self.pg_store_page, int(bool(self.att_page))  # (m: the main cores' pages past the formats')
        size = max(0xC000, 2 * page * (len(self.paged) + m)) + 0x3000 * len([f for f in self.tables if f in self.paged])
        size += self.helper_store_pages * page
        ch = self.pg_channels[0]
        assert self.pg_split or not m
        return 24 * (ch % 2) + 24 - (n + m if self.pg_split else 2 * n), 0x80000 - size, size

    @property
    def helper_store_pages(self) -> int:
        """(``pg_store``) The helpers' page store's room past the formats' pages, in pages of PG_ROOM: QSA's five
        pages' (``QSA_STORE_PAGES``), an hcd's and an hcu's (``hcs_page``), the model's (``model_pages``)."""
        return QSA_STORE_PAGES * int(self.qsa > 0) + 2 * int(bool(self.hcs_page)) + len(self.model_pages)

    @property
    def pg_store_page(self) -> int:
        """Bytes of a page's stream at most (``pg_store``), its state and wake words included."""
        return -(-(3 * PG_ROOM // 2 + 64) // 64) * 64

    def pg_halves(self) -> tuple[tuple[int, int, int, int], ...]:
        """Per page store (``pg_split``: per core half) (channel, first BD, store address, bytes)."""
        bd0, base, size = self.pg_store
        if not self.pg_split:
            return ((self.pg_channels[0], bd0, base, size),)
        qp = self.helper_store_pages * self.pg_store_page  # (the helpers' pages past the formats')
        n, main = len(self.pages), (size - qp) // 2
        return ((4, bd0, base, main), (5, 48 - n - self.helper_pages, base + main, size - main))

    def _page_spec(self) -> paging.PageSpec:
        """The pager of the paged formats (main core: half 0, helper: half 1)."""
        (h0, c0), (h1, c1) = (paging.request(stream_id=i, channel=ch) for i, ch in zip(PG_REQ_ID, self.pg_channels))
        bd0 = self.pg_store[0]
        bd1 = self.pg_halves()[1][1] if self.pg_split else bd0 + len(self.pages)
        return paging.PageSpec(state=0x70000 + PG_STATE, wake=PG_WAKE, hdr=(h0, h1), bd0=(bd0, bd1), ctl=(c0, c1))

    def page_store(self) -> tuple[paging.Store, ...] | None:
        """The compiled design's page stores (the paged formats' pages of the main cores, then of the helpers; ``pg_split``:
        a store per core half), checked against the design's configuration; None without paged formats."""
        if not self.paged:
            return None
        wd = os.path.dirname(self._program.insts_path)
        fp = f"{self.pfx}m"

        def pager(h: int, row: int, stack: int) -> paging.Pager:
            pages = gemv.page_entries(fp, self.pages, h)
            calls = {f"{fp}_mmv": tuple(e for es in pages.values() for e in es)}
            hcm = h == 1 and bool(self.hcs_page)
            pgm = {gemv.page_name(g): f"{self.pfx}_pgm_{'_'.join(f.lower() for f in g)}" for g in self.pgm_pages} \
                if hcm else {}
            if pgm:  # (8 slots: an hcu's mix, ``hmix``, K_HTMIX: the page of its tiles' format's second entry, in since
                # the tile's answer)
                assert not self.qtails, "hc: no qtails designs (``pgq``, the pages' second entries)"
                for name, entry in pgm.items():
                    pages[name] = (*pages[name], entry)
                calls[f"{self.pfx}_hmix"] = tuple(pgm.values())
            if h == 1 and self.route_page:  # (the routing: the helper's page after the formats', ``route_page``)
                pages["ROUTE"] = calls[f"{self.pfx}_hbegin"] = (f"{self.pfx}_pgr_route",)
            if pgm:
                calls[f"{self.pfx}_hbegin"] = (*calls.get(f"{self.pfx}_hbegin", ()), *pgm.values())
            if h == 1 and self.hc_page:  # (a combine's work and the Engram's: the helper's pages after those, ``hc_page``)
                pages["HCC"] = (f"{self.pfx}_pgr_hcc",)
                pages["ENG"] = (f"{self.pfx}_pgr_eng",)
                calls[f"{self.pfx}_htask"] = (f"{self.pfx}_pgr_hcc", f"{self.pfx}_pgr_eng")
                if self.qsa:  # (QSA's pooled keys, scores, selection and gather: the ones after them)
                    for name in ("IDX", "SCORE", "SEL", "GTH", "GUN"):
                        pages[name] = (f"{self.pfx}_pgr_{name.lower()}",)
                        calls[f"{self.pfx}_htask"] += pages[name]
                if self.hcs_page:  # (8 slots: an hcd's and an hcu's state work, ``hcs_page``)
                    pages["HCD"] = (f"{self.pfx}_pgr_hcd", f"{self.pfx}_pgr_hcoef")
                    pages["HCU"] = (f"{self.pfx}_pgr_hcu",)
                    calls[f"{self.pfx}_htask"] += pages["HCD"] + pages["HCU"]
            if h == 1 and self.ink_page:  # (the residual stream's work: the helper's page after those, ``ink_page``)
                pages["INK"] = (f"{self.pfx}_pgr_ink",)
                pages["MIX"] = (f"{self.pfx}_pgr_mix",)
                calls[f"{self.pfx}_htask"] = (f"{self.pfx}_pgr_ink", f"{self.pfx}_pgr_mix")
            if h == 1 and self.qtails and self.moe:  # (a gate / up group's epilogue: an entry of every format's page, the
                # page of its tiles' format is in: ``hqgu``)
                pgq = {gemv.page_name(g): f"{self.pfx}_pgq_{'_'.join(f.lower() for f in g)}" for g in self.pages}
                for name, entry in pgq.items():
                    pages[name] = (*pages[name], entry)
                calls[f"{self.pfx}_htask"] = (*calls.get(f"{self.pfx}_htask", ()), *pgq.values())
            if h == 0 and self.pg_pairs:  # (the B_PAIR blocks: the BFP16 page's second entry)
                name = gemv.page_name(next(g for g in self.pages if "BFP16" in g))
                pages[name] = (*pages[name], f"{self.pfx}_pgp_bfp16")
                calls[f"{self.pfx}_slots"] = pages[name][1:]
            if h == 0 and self.att_page:  # (the attention's gates: the main core's page after the formats')
                pages["ATT"] = (f"{self.pfx}_pgr_mgate", f"{self.pfx}_pgr_mrelay")
                calls[f"{self.pfx}_mgate"] = pages["ATT"][:1]
                calls[f"{self.pfx}_mrelay"] = pages["ATT"][1:]
            for name, entries, caller in self.model_pages if h == 1 else ():  # (the model's, ``model_pages``)
                pages[name] = entries
                calls[caller] = (*calls.get(caller, ()), *entries)
            pgx = {gemv.page_name((f,)): f"{self.pfx}_pgx_{f.lower()}" for f, _ in self.xpages} if h == 0 else {}
            for name, entry in pgx.items():  # (an expert format's page: its tiles' collect, where it has room)
                assert len(pages[name]) == 1, f"{name}: collect calls the page's entry 1"
                pages[name] = (*pages[name], entry)
            if pgx:
                calls[f"{self.pfx}_collect"] = tuple(pgx.values())
            pgh = {gemv.page_name(g): f"{self.pfx}_pgh_{'_'.join(f.lower() for f in g)}" for g in self.pgh_pages} \
                if h == 0 else {}
            for name, entry in pgh.items():  # (8 slots: an hcu tile's placement, ``cbody``: its format's page's second
                # entry, in since the tile's GEMV)
                assert len(pages[name]) == 1, f"{name}: cbody calls the page's entry 1"
                pages[name] = (*pages[name], entry)
            if pgh:
                cb = f"{self.pfx}_cbody" if self.xpages else f"{self.pfx}_collect"
                calls[cb] = (*calls.get(cb, ()), *pgh.values())
            xacc = {gemv.page_name((f,)): f"{self.pfx}_{'pga' if h == 0 else 'pha'}_{f.lower()}" for f in self.xacc}
            for name, entry in xacc.items():  # (8 slots: a down tile's acc, the page's entry after pgx; the helper's
                # second, its command's: ``acc4``, K_HACC8)
                k = 2 - h + (name in pgm)
                assert len(pages[name]) == k, f"{name}: {entry} is entry {k}"
                pages[name] = (*pages[name], entry)
            if xacc:
                caller = f"{self.pfx}_acc4" if h == 0 else f"{self.pfx}_htask"
                calls[caller] = (*calls.get(caller, ()), *xacc.values())
            return paging.link(wd, pages=pages, pager=f"{fp}_pg_request", calls=calls,
                               roots=(f"{self.pfx}_tile", *[f"{self.pfx}_collect"] * bool(pgx or pgh),
                                      *[f"{self.pfx}_acc4"] * bool(self.xacc),
                                      *[f"{self.pfx}_mgate", f"{self.pfx}_mrelay"] * bool(self.att_page)) if h == 0 else
                               (f"{self.pfx}_htask", *[f"{self.pfx}_hmix"] * hcm,
                                *dict.fromkeys(c for _, _, c in self.model_pages)), stack=stack,
                               cores=[(c, row) for c in range(COLS)], state=PG_STATE, wake=PG_WAKE,
                               stream_id=PG_PAGE_ID[h], optional=tuple(e for n, e in pgx.items() if n not in xacc))
        pagers = []
        for h, (row, stack) in enumerate(zip((self.MAIN_ROW, self.HELPER_ROW), self.stacks)):
            pg = pager(h, row, stack)
            data = {f: tuple((a - 0x70000, t) for a, t in zip(self.tab[h], table_copies(slot(f).mmv_table(f))))
                    for f in self.paged if f in self.tables}  # (a format with a table gets a separate page)
            pagers.append(dataclasses.replace(pg, data=data) if data else pg)
        halves = self.pg_halves()
        groups = [tuple(pagers)] if len(halves) == 1 else [(pg,) for pg in pagers]
        stores = tuple(paging.Store(base=base, size=size, channel=ch, bd0=bd0, pagers=g)
                       for (ch, bd0, base, size), g in zip(halves, groups))
        for store in stores:
            store.check(wd, range(COLS))
        return stores

    def page_prologue(self, stores: tuple[paging.Store, ...]) -> np.ndarray:
        """The transaction that makes the pages loadable: the stores and their BDs in every memtile, every paging core's
        state words cleared (a configuration rewrites the slot's start with the startup code)."""
        t = txn.Txn()
        for store in stores:
            store.load(t, range(COLS))
        for c in range(COLS):
            for row in (self.MAIN_ROW, self.HELPER_ROW):
                t.write32(txn.tile_address(c, row, PG_STATE), 0)
        return t.words()

    @property
    def d_cols(self) -> list[int]:
        """The columns whose model cores drain a D stream."""
        return []

    def _extra_workers(self, s: _Streams) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        """The model cores' workers and their D streams (column, ObjectFifo, in ``d_cols`` order), on the shared
        streams ``s`` (their locks: ``_locks``)."""
        return [], []

    def _acc_type(self) -> type:
        """(moe) The type of ``_acc``'s buffers."""
        raise NotImplementedError

    def _acc(self, c: int) -> Buffer:
        """(moe) Column c's memory of acc (fp32 [slot][hidden] at ``ACC_AT``, a window of 32 past its end): scratch of a
        model core that the main core reaches (north of it) and that the MoE phases leave idle."""
        raise NotImplementedError

    def _pins(self) -> dict[str, int]:
        """L1 addresses of the model cores' buffers (their symbol names)."""
        return {}

    def _x_rows(self) -> tuple[int, ...]:
        """(bcast) The rows of the model's cores that take the X stream."""
        return ()

    def _help(self, c: int) -> tuple[Kernel, Buffer]:
        """(help_flag) Column c's helper's model kernel (kernel(buffer, the x panels)) and its buffer."""
        raise NotImplementedError

    def get_mlir_artifact(self) -> Module:
        p, P = self.pfx, self.PREFIX
        bf, u8, i32, f32 = np.dtype[bfloat16], np.dtype[np.uint8], np.dtype[np.int32], np.dtype[np.float32]
        a_ty = np.ndarray[(self.tile_bytes,), u8]
        x_ty = np.ndarray[(XB // 2,), bf]
        c_ty = np.ndarray[(C_LEN,), bf]
        rr_ty = np.ndarray[(self.R_LEN,), bf]  # (an R object)
        cmd_ty = np.ndarray[(CMD_WORDS,), i32]
        # (16 slots: the answers' 1 / rms alone; the helper's partial rows in its accumulators, hacc)
        r_ty = np.ndarray[(8 * self.slots if self.slots == 16 else self.yn,), f32]
        hacc_ty = np.ndarray[(2 * self.yn,), f32]
        W = self.workspace()
        ws_ty = np.ndarray[(W["size"] // 4,), i32]
        xp_ty = np.ndarray[(self.xp_bytes,), u8]
        xs_ty = np.ndarray[(self.xs_bytes,), u8]
        hs_ty = np.ndarray[(self.hs_bytes,), u8]
        # (the helper's squares; a states design's coefficient sets after them, [set 8][state 8][slot 4]: ``hcoef``)
        sq_ty = np.ndarray[(8 * self.slots + (256 if self.states else 0),), f32]
        hres_ty = np.ndarray[(max(self.hres_bytes, 4) // 4,), f32]  # (8 slots: slots 4 .. 7's residual)
        oh_ty = np.ndarray[(ONEHOT.size,), np.dtype[np.int8]]  # (8 slots: the B operands of the helper's 16-k sums)
        s8 = self.slots >= 8  # (16 slots: the 8-slot machinery per lane)
        s16 = self.slots == 16
        win_ty = np.ndarray[(2 * WIN_FLOATS,), f32]  # (16 slots: two windows)
        hst_ty = np.ndarray[(4,), i32]  # (help_flag: the helper's count of model work)
        # (states: the column's states, the banks, a blend's f / gn and its g (then its output), ``hink``, ``hblend``)
        ist_ty = np.ndarray[((INK_STATES + 2 * INK_BANKS + 3) * SLOTS * self.h8,), f32]

        def kernel(name: str, *args: type) -> Kernel:
            return Kernel(f"{p}_{name}", "kernel.o", list(args))

        # the main core's kernels by the names ``_main_core`` takes them (moe: the sub-phases', before its acc buffer)
        km_moe = {"sub": kernel("sub", ws_ty, cmd_ty), "lstrip": kernel("lstrip", ws_ty, cmd_ty)} if self.moe else {}
        if self.moe and s8:  # (a down tile's acc of slots 4 .. 7 on the helper, F_EMITA's rounds of them)
            assert self.ACC8_AT, "an MoE design of 8 slots: the model's ACC8_AT"
            km_moe |= {"hacc8c": kernel("hacc8c", ws_ty, cmd_ty), "acc4": kernel("acc4", ws_ty, self._acc_type())}
        km_moe |= {"qgu": kernel("qgu", ws_ty, cmd_ty)} if self.moe and self.qtails else {}
        km = {"xgate": kernel("mgate", x_ty, ws_ty, xp_ty)} if self.gate else {}
        if self.rot:  # (the rotations: the helper's, these the main core's commands)
            km |= {"psq": kernel("cpsq", x_ty, ws_ty, cmd_ty), "rote": kernel("crote", a_ty, ws_ty, cmd_ty),
                   "rotx": kernel("crotx", x_ty, a_ty, ws_ty, cmd_ty)}
            km |= {"wpupd": kernel("wpupd", a_ty, ws_ty)} if self.post else {}
        km |= {"ccoef": kernel("ccoef", x_ty, ws_ty, cmd_ty)} if self.states and not self.hc else {}
        if self.ink:
            km |= {"cinkh": kernel("cinkh", x_ty, ws_ty), "cink": kernel("cink", a_ty, x_ty, ws_ty, cmd_ty),
                   "cips": kernel("cips", a_ty, ws_ty, cmd_ty)}
        if self.hc:  # (the partial sums, an hcu's x gamma and a combine's inject objects, ``hxr``; a combine's stream
            # objects; an hcu's mix, which an MoE design of 8 slots asks for in its acc4 loop, ``hacc8c``)
            km |= {"hxr": kernel("hxr", x_ty, ws_ty, cmd_ty), "hcombc": kernel("hcombc", x_ty, a_ty, ws_ty, cmd_ty),
                   "hemit": kernel("hemit", ws_ty, c_ty)}
            km |= {} if self.moe and s8 else {"htmixc": kernel("htmixc", ws_ty, cmd_ty)}
        km |= {"begin": kernel("begin", x_ty, ws_ty, cmd_ty, np.int32, *[win_ty] * s16)}
        if self.norm_objs:
            km |= {"nbegin": kernel("nbegin", a_ty, ws_ty), "strip_n": kernel("strip_n", x_ty, a_ty, ws_ty, cmd_ty)}
        # (collect's and emit's last argument: moe's acc, the experts' partials of the column, fp32 on the slots' grids
        # in ``_acc``'s buffer; 8 slots' hres)
        ea = ([self._acc_type()] if self.moe else []) + [hres_ty] * s8
        km |= {"strip": kernel("strip", x_ty, ws_ty, cmd_ty), "inp": kernel("input", ws_ty, cmd_ty, xs_ty),
               "inv": kernel("inv", r_ty, ws_ty),
               "tcmd": kernel("cmdn" if s16 else "cmd", a_ty, ws_ty, cmd_ty, xs_ty),
               "tile": kernel("tile", *[a_ty] * (not s16), ws_ty, xp_ty, xs_ty),
               "collect": kernel("collect", r_ty, ws_ty, *ea, *[win_ty, win_ty, hacc_ty] * s16),
               "emit": kernel("emit", ws_ty, c_ty, *ea),
               "relay": kernel("mrelay", rr_ty, c_ty, ws_ty, xp_ty) if self.gate else kernel("relay", c_ty, c_ty)}
        km |= {"psums": kernel("psums", x_ty, ws_ty)} if self.post else {}
        k_htask = kernel("htask", cmd_ty, r_ty, hs_ty, sq_ty, xp_ty, *[hacc_ty] * s16, *[hres_ty, oh_ty] * s8,
                         *[ist_ty] * self.ink, *[hst_ty] * bool(self.help_flag))
        hc8 = self.hc and s8
        # (8 slots: hpost leaves the mix of the rows the main core placed before an hcu tile to hmix, after the command's
        # release, in hmx: its count of mixes pending (0 or 1), the main core's workspace, the mix's end; else the mix's
        # x panels)
        k_hpost = kernel("hpost", cmd_ty, hst_ty if hc8 else xp_ty) if self.hc else None
        k_hmix = kernel("hmix", hst_ty, hres_ty) if hc8 else None

        mr, hr = self.MAIN_ROW, self.HELPER_ROW
        akw, amt = ({"transport": Transport.dma(Packet(AID))}, {"port": Port.dma(A_MT)}) if self.a_bcast else ({}, {})
        a_l3 = [ObjectFifo(a_ty, name=f"{P}_A{c}", depth=self.A_DEPTH, **akw) for c in range(COLS)]
        a_l1 = [a_l3[c].cons(depth=self.A_DEPTH, **amt).forward(tile=Tile(c, 1), depth=self.A_FWD, name=f"{P}_a{c}")
                for c in range(COLS)]
        # (moe: the X stream packet-switched, its channel also carries the control packets into the shim's TileControl)
        x_l3 = [ObjectFifo(x_ty, name=f"{P}_X{c}", depth=self.X_DEPTH,
                           **({"transport": Transport.dma(Packet(XID))} if self.moe or self.bcast else {})) for c in range(COLS)]
        if self.bcast:  # (past the memtile too: the broadcast shares the cores' channels)
            x_l1 = [ObjectFifo(x_ty, name=f"{P}_x{c}", depth=1, transport=Transport.dma(Packet(XC_ID))) for c in range(COLS)]
            for c in range(COLS):
                ObjectFifoLink(x_l3[c].cons(depth=self.X_DEPTH), x_l1[c].prod(), Tile(c, 1))
        else:
            x_l1 = [x_l3[c].cons(depth=self.X_DEPTH).forward(tile=Tile(c, 1), depth=1, name=f"{P}_x{c}")
                    for c in range(COLS)]
        x_kw = {"port": Port.dma(X_CH)} if self.bcast else {}  # (a consumer's X channel: the broadcast's route names it)
        c_fifos = [ObjectFifo(c_ty, name=f"{P}_C{c}", depth=2) for c in range(COLS)]
        cmds = [ObjectFifo(cmd_ty, name=f"{P}_cmd{c}", depth=2) for c in range(COLS)]
        m_fifos = [ObjectFifo(c_ty, name=f"{P}_M{c}", depth=2) for c in range(COLS)] if self.msg else []
        r_fifos = [ObjectFifo(rr_ty, name=f"{P}_R{c}", depth=2) for c in range(COLS)] if self.relay else []
        # (16 slots: one buffer, the helper's partial rows of a row tile's chunks accumulated in it)
        ress = [ObjectFifo(r_ty, name=f"{P}_res{c}", depth=1 if s8 and self.tables else 2) for c in range(COLS)]

        workers = []
        self._locks: list[Lock] = []  # (the model's: ``_extra_workers``)
        self._flows: list = []  # (the model's packet flows: ``_extra_workers``)
        self._dmas: list = []  # (16 slots: the row windows' BD chains, ``_windows``)
        self._win_probe: list = []  # (16 slots: per column the memtile, the window streams, the rows buffer)
        xps, m_ws, m_xs, sqs = [], [], [], []
        pg_main, pg_help, pg_locks, pg_flows = self._page_parts()
        grids = self._grids()
        # (paged: the main cores take COLS + their column, not a constant 0 in column 0, which can give its control code
        # another size: every core's resident kernels must lie where the pages were linked, ``paging.link``)
        for c in range(COLS):
            ws = Buffer(ws_ty, name=f"{P}_ws{c}", **({"tile": Tile(c, mr)} if self.LENDS_WS else {}))
            m_ws.append(ws)
            hres = [Buffer(hres_ty, name=f"{P}_hres{c}", tile=Tile(c, hr))] if s8 else []
            # (16 slots: the row windows' buffers, the helper's accumulators)
            wins = self._windows(c, win_ty) + [Buffer(hacc_ty, name=f"{P}_hacc{c}", tile=Tile(c, hr))] if s16 else []
            oh = [Buffer(oh_ty, name=f"{P}_oh{c}", tile=Tile(c, self.HS8_ROW), initial_value=ONEHOT)] if s8 else []
            xp = Buffer(xp_ty, name=f"{P}_xp{c}", tile=Tile(c, hr))  # (the x panels in the helper's memory)
            xps.append(xp)
            xs = Buffer(xs_ty, name=f"{P}_xs{c}", tile=Tile(c, mr))
            m_xs.append(xs)
            hs = Buffer(hs_ty, name=f"{P}_hs{c}", tile=Tile(c, self.HS8_ROW if s8 else hr))
            sq = Buffer(sq_ty, name=f"{P}_sq{c}", tile=Tile(c, self.HS8_ROW if s8 else hr))
            sqs.append(sq)
            main = {"a_f": a_l1[c].cons(depth=3 if s16 else self.A_L1),
                    "x_f": x_l1[c].cons(depth=self.x_l1_depth, **x_kw), "c_f": c_fifos[c].prod(), "cmd_f": cmds[c].prod(),
                    "res_f": ress[c].cons()}
            main |= {"m_f": m_fifos[c].prod()} if self.msg else {}
            main |= {"r_f": r_fifos[c].cons()} if self.relay else {}
            main |= km_moe | ({"acc": self._acc(c)} if self.moe else {}) | ({"hres": hres[0]} if s8 else {})
            main |= dict(zip(("win_out", "win_in", "hacc"), wins)) | km
            main |= {"ws": ws, "xp": xp, "xs": xs, "col": (COLS if self.paged else 0) + c}
            main |= {f"placed{i}": b for i, b in enumerate([*pg_main.get(c, []), *grids.get((c, 0), []), *self._act_tab(c)])}
            workers.append(_worker(self._main_core, main, tile=Tile(c, mr), stack_size=self.stacks[0],
                                   dynamic_objfifo_lowering=True, while_true=False))
            help_args = {}
            if self.help_flag:
                hk, hb = self._help(c)
                help_args = {"hst": Buffer(hst_ty, name=f"{P}_hst{c}", tile=Tile(c, hr), initial_value=np.zeros(4, np.int32)),
                             "hk": hk, "hb": hb}
            helper = {"cmd_f": cmds[c].cons(), "res_f": ress[c].prod(), "htask": k_htask, "hs": hs, "sq": sq, "xp": xp}
            helper |= {"hpost": k_hpost} if self.hc else {}
            helper |= {"hmix": k_hmix, "hmx": Buffer(hst_ty, name=f"{P}_hmx{c}", tile=Tile(c, hr),
                                                     initial_value=np.zeros(4, np.int32))} if hc8 else {}
            helper |= {"hacc": wins[2]} if s16 else {}
            helper |= {"hres": hres[0], "oh": oh[0]} if s8 else {}
            # (ink: the column's states in the helper's south neighbour, idle in these designs)
            helper |= {"ist": Buffer(ist_ty, name=f"{P}_ist{c}", tile=Tile(c, self.HS8_ROW))} if self.ink else {}
            helper |= help_args
            # (``plan_h``: the expert object's plan, used through its address)
            plan = [Buffer(np.ndarray[(self.plan_bytes // 4,), np.dtype[np.int32]], name=f"{P}_plan{c}", tile=Tile(c, hr),
                           address=self.l1_8()["h_plan"])] if self.plan_h else []
            helper |= {f"placed{i}": b for i, b in enumerate([*pg_help.get(c, []), *grids.get((c, 1), []), *plan,
                                                               *self._sig_tab(c)])}
            workers.append(_worker(self._helper_core, helper, tile=Tile(c, hr), stack_size=self.stacks[1],
                                   dynamic_objfifo_lowering=True, while_true=False))
        s = _Streams(p=p, a_ty=a_ty, x_ty=x_ty, c_ty=c_ty, r_ty=rr_ty, a_l1=a_l1, x_l1=x_l1, m_fifos=m_fifos, r_fifos=r_fifos,
                     ws=m_ws, xs=m_xs, xp=xps, sq=sqs, x_kw=x_kw)
        extra, d_fifos = self._extra_workers(s)
        workers += extra
        a_prod = [f.prod(tile=Tile(c, 0), port=Port.dma(self.ENDPOINTS["A"][1])) for c, f in enumerate(a_l3)]
        x_prod = [f.prod(tile=Tile(c, 0), port=Port.dma(self.ENDPOINTS["X"][1])) for c, f in enumerate(x_l3)]
        c_cons = [f.cons(tile=Tile(c, 0), port=Port.dma(self.ENDPOINTS["C"][1])) for c, f in enumerate(c_fifos)]
        d_cons = [f.cons(tile=Tile(c, 0), port=Port.dma(self.ENDPOINTS["D"][1])) for c, f in d_fifos]
        d_len = [math.prod(f.shape) * np.dtype(f.dtype).itemsize // 2 for _, f in d_fifos]  # (whole objects)
        a_n, x_n, c_n = COLS * self.tile_bytes // 2, COLS * XB // 2, COLS * C_LEN + sum(d_len)

        def seq(W_, ACT, OUT, a_h, x_h, c_h, d_h):  # the probe: one task per stream, in ENDPOINTS order
            for c in range(COLS):
                a_h[c].fill(W_, linear_tap(a_n, c * self.tile_bytes // 2, self.tile_bytes // 2))
            for c in range(COLS):
                x_h[c].fill(ACT, linear_tap(x_n, c * XB // 2, XB // 2))
            for c in range(COLS):
                c_h[c].drain(OUT, linear_tap(c_n, c * C_LEN, C_LEN), wait=True)
            for c in range(len(d_h)):
                d_h[c].drain(OUT, linear_tap(c_n, COLS * C_LEN + sum(d_len[:c]), d_len[c]), wait=True)
            # (the rows buffers' streams, which the host's tasks run: awaited tasks make aiecc route the memtiles'
            # task-complete tokens, which ``Sequence.mem_task`` waits for)
            wins = [f.endpoint(mem).task(Bd(b, tap=TAP((WIN_FLOATS,), 0, [WIN_FLOATS], [1])), wait=True)
                    for mem, f_out, f_in, bufs in self._win_probe for f in (f_out, f_in) for b in bufs]
            for t in wins:
                t.start()
            for t in wins:
                t.await_()

        rt = Runtime(seq, [np.ndarray[(a_n,), bf], np.ndarray[(x_n,), bf], np.ndarray[(c_n,), bf],
                           a_prod, x_prod, c_cons, d_cons])
        for f in pg_flows + self._flows:
            rt.add_flow(f)
        for lk in pg_locks + self._locks:
            rt.add_lock(lk)
        for d in self._dmas:
            rt.add_tile_dma(d)
        module = Program(NPU2(), rt, workers=workers).resolve_program()
        self._place(module, W["size"])
        return module

    def _main_core(self, *, a_f, x_f, c_f, cmd_f, res_f, m_f=None, r_f=None, sub=None, lstrip=None, qgu=None, acc=None,
                   hres=None, hacc8c=None, acc4=None,
                   win_out=None, win_in=None, hacc=None, xgate=None, psq=None, rote=None, rotx=None, wpupd=None,
                   ccoef=None, cinkh=None, cink=None, cips=None, hxr=None, hcombc=None, hemit=None, htmixc=None, begin,
                   nbegin=None, strip_n=None, strip, inp, inv, tcmd, tile, collect, emit, relay, psums=None, ws, xp, xs,
                   col, **placed):
        """The main core's program (a Worker's: ``_worker``): per phase its metadata, which the helper's command turns
        into the state words (``protocol.STATE``), then the objects and commands they count. placed: buffers no code
        here names, read through their addresses (the activation table's copies, the gather tables, the pager's state
        words and the column's page store); 16 slots: tcmd is ``cmdn``, a tile's command, the next one's before this
        one's collect (``tiles16``)."""
        s16, i_st = self.slots == 16, self.workspace()["st"] // 4
        wins = (win_out, win_in, hacc) if s16 else ()  # (16 slots: the window buffers, the helper's accumulators)
        ea = tuple(b for b in (acc, hres) if b is not None)  # (collect's and emit's last arguments: moe's acc buffer,
        # 8 slots' hres)

        def n(word: int) -> object:  # a count of the state words
            return ws[i_st + word]

        def command(call: Callable[..., None]) -> None:  # a strip of the input object: the helper's command
            c = cmd_f.acquire(1)
            call(c)
            cmd_f.release(1)

        def answer() -> None:
            res_f.acquire(1)
            res_f.release(1)

        def ask(call: Callable[..., None]) -> None:  # a command and its answer
            command(call)
            answer()

        def x_asks(word: int, k: Kernel) -> None:  # per X object a command k(x, ws, cmd)
            for _ in range_(n(word)):
                x = x_f.acquire(1)
                ask(lambda c, x=x: k(x, ws, c))
                x_f.release(1)

        def strips(call: Callable[..., None]) -> None:  # (packed: the object's strips, the next command before an answer)
            command(call)
            if self.packed:
                for _ in range_(n(S_NXS1)):
                    ask(call)
            answer()

        def emits() -> None:
            for f, word in [(c_f, S_NE)] + ([(m_f, S_NM)] if m_f is not None else []):
                for _ in range_(n(word)):
                    o = f.acquire(1)
                    emit(ws, o, *ea)
                    f.release(1)

        def hemits() -> None:  # (hc: the C objects of the helper's command before, ``hemit``; no M object is pending)
            for _ in range_(n(S_NE)):
                o = c_f.acquire(1)
                hemit(ws, o)
                c_f.release(1)

        def inputs() -> None:  # the sum panels, the 1 / rms
            for _ in range_(n(S_NIN)):
                c = cmd_f.acquire(1)
                inp(ws, c, xs)
                cmd_f.release(1)
                r = res_f.acquire(1)
                inv(r, ws)
                res_f.release(1)

        def tiles16() -> None:  # (16 slots) tile i + 1's command before tile i's collect: the helper runs it meanwhile
            # (two A objects held; the helper's partial rows in its accumulators, a row tile's by its parity: ``htask``'s
            # K_TILE). Our half reads the A object the helper's last command named (``cmdn``): the last tile acquires
            # none, as the lowering's acquire of an object already held is a lock acquire of 0, "equal to 0", which
            # waits for the next object to have left
            for _ in range_(n(S_NT1)):  # (once: a phase with tiles)
                a = a_f.acquire(1)
                command(lambda k, a=a: tcmd(a, ws, k, xs))
                for _ in range_(n(S_NTM1)):
                    w = a_f.acquire(2)
                    tile(ws, xp, xs)
                    r = res_f.acquire(1)
                    command(lambda k, w=w: tcmd(w[1], ws, k, xs))
                    collect(r, ws, *ea, *wins)
                    res_f.release(1)
                    a_f.release(1)
                    emits()
                tile(ws, xp, xs)
                r = res_f.acquire(1)
                collect(r, ws, *ea, *wins)
                res_f.release(1)
                a_f.release(1)
                emits()

        def tiles() -> None:
            if s16:
                return tiles16()
            for _ in range_(n(S_NT)):
                a = a_f.acquire(1)
                c = cmd_f.acquire(1)
                tcmd(a, ws, c, xs)
                cmd_f.release(1)
                tile(a, ws, xp, xs)
                r = res_f.acquire(1)
                collect(r, ws, *ea, *wins)
                res_f.release(1)
                a_f.release(1)
                if acc4 is not None:  # (8 slots: a down tile's acc, slots 4 .. 7 on the helper meanwhile; hc: or an hcu
                    # stream's rows complete, the helper's mix)
                    for _ in range_(n(S_NHA8)):
                        command(lambda c: hacc8c(ws, c))
                        acc4(ws, acc)
                        answer()
                if htmixc is not None:  # (hc: an hcu stream's rows complete: the helper's mix)
                    for _ in range_(n(S_NHM)):
                        ask(lambda c: htmixc(ws, c))
                if qgu is not None:  # (a group of gate / up row tiles through: its epilogue on the helper)
                    for _ in range_(n(S_NQGU)):
                        ask(lambda c: qgu(ws, c))
                emits()  # (after the last tile: the phase's last outputs too)

        for _ in forever_():
            x = x_f.acquire(1)
            c = cmd_f.acquire(1)
            begin(x, ws, c, col, *wins[:1])  # (a phase's metadata: the helper's command fills our state)
            cmd_f.release(1)
            answer()
            x_f.release(1)
            if psums is not None:
                for _ in range_(n(S_NPS)):  # (a header: the partial sums object)
                    x = x_f.acquire(1)
                    psums(x, ws)
                    x_f.release(1)
            if hxr is not None:  # (hc: the partial sums objects, the helper's coefficient sets; an hcu's x gamma objects,
                # staged on the helper for its mix, before its states (the host fills them before the down's sync); a
                # combine's inject object (the helper's streams' weights; the Engram's: its partial sums, then its value;
                # an Engram sums phase's objects, its sums out after its last: a combine runs no pass of its own, whose
                # emits would send them again). One loop: 320 B less of control code)
                for _ in range_(n(S_NHI)):
                    x = x_f.acquire(1)
                    ask(lambda c, x=x: hxr(x, ws, c))
                    hemits()
                    x_f.release(1)
            if ccoef is not None:
                x_asks(S_NCF, ccoef)  # (F_COEF: the partial sums object, the helper's coefficient sets)
            if psq is not None:
                x_asks(S_NPQ, psq)  # (rotated x: the partial sums object)
            if nbegin is not None:
                for _ in range_(n(S_NNO)):  # the input under its norm-weight objects (the helper's work)
                    a = a_f.acquire(1)
                    nbegin(a, ws)
                    for _ in range_(n(S_NXN)):
                        x = x_f.acquire(1)
                        strips(lambda c, x=x, a=a: strip_n(x, a, ws, c))
                        x_f.release(1)
                    a_f.release(1)
            for _ in range_(n(S_NXP)):  # or without
                x = x_f.acquire(1)
                strips(lambda c, x=x: strip(x, ws, c))
                x_f.release(1)
            if self.moe:  # (the object's own passes, or an expert object's sub-phases, which the helper sets up)
                for _ in range_(n(S_NSUB)):
                    for _ in range_(n(S_NSUBC)):
                        ask(lambda c: sub(ws, c))
                    for _ in range_(n(S_NLS)):  # (a down's input: strips from the hold buffer)
                        ask(lambda c: lstrip(ws, c))
                    inputs()
                    emits()  # (the routing's objects, the combine's residual)
                    tiles()  # (a PARO gate / up's last: its hold buffer's rotation object, the helper's ``hrot``)
            else:
                inputs()
                if psums is not None:
                    emits()  # (a header: the updated residual slice)
                tiles()
            if hcombc is not None:  # (hc: a combine, after its inject object, ``hxr``) per stream its object under the
                # next mixer's gamma (A; the Engram's: per stream an A object, the stream's history object before its
                # own): updated by the helper, out with its x gamma; the sums last
                for _ in range_(n(S_NHA)):
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NHC)):
                        x = x_f.acquire(1)
                        ask(lambda c, x=x, a=a: hcombc(x, a, ws, c))
                        hemits()
                        x_f.release(1)
                    a_f.release(1)
            if self.ink:  # (F_INK) the residual stream's step on the phase's rows, per part of the step (several
                # sequences' slots): its history window out, the helper's step (its history: X, the taps: A); then the
                # next mix's partial sums (the queries: the next A object), cur's slice and the partial sums out
                for _ in range_(n(S_NINK)):
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NPART)):
                        x = x_f.acquire(1)
                        cinkh(x, ws)
                        emits()
                        ask(lambda c, x=x, a=a: cink(a, x, ws, c))
                        x_f.release(1)
                    a_f.release(1)
                    for _ in range_(n(S_NIQB)):
                        a = a_f.acquire(1)
                        ask(lambda c, a=a: cips(a, ws, c))
                        emits()  # (cur's slice, the partial sums; a bank's copy, the message mixes' sums)
                        a_f.release(1)
            if rote is not None:
                for _ in range_(n(S_NRA)):  # (F_ROTE) the residual's rotated copies, per rotation object
                    a = a_f.acquire(1)
                    for _ in range_(n(S_NGA)):
                        ask(lambda c, a=a: rote(a, ws, c))
                        emits()
                    a_f.release(1)
                for _ in range_(n(S_NRX)):  # (F_ROTX) the column's slice, per X object
                    x = x_f.acquire(1)
                    for _ in range_(n(S_NRP)):
                        a = a_f.acquire(1)
                        if wpupd is not None:
                            for _ in range_(n(S_NWP)):  # (an R phase's first: the residual's update, its sums)
                                wpupd(a, ws)
                                emits()
                        for _ in range_(n(S_NGA)):
                            ask(lambda c, x=x, a=a: rotx(x, a, ws, c))
                            emits()
                        a_f.release(1)
                    x_f.release(1)
            for _ in range_(n(S_NSKIP)):  # the other cores' X objects (gate: a q object's gates)
                x = x_f.acquire(1)
                if xgate is not None:
                    xgate(x, ws, xp)
                x_f.release(1)
            for _ in range_(n(S_NASKIP)):  # and A objects
                a_f.acquire(1)
                a_f.release(1)
            if self.ink:  # (interleaved: per group an X object and its A objects, then the tail's A objects: EGRP)
                for _ in range_(n(S_NEGRP)):
                    x_f.acquire(1)
                    x_f.release(1)
                    for _ in range_(n(S_NEGA)):
                        a_f.acquire(1)
                        a_f.release(1)
                for _ in range_(n(S_NETL)):
                    a_f.acquire(1)
                    a_f.release(1)
            if r_f is not None:
                for _ in range_(n(S_NR)):  # the model core's outputs -> C
                    r = r_f.acquire(1)
                    o = c_f.acquire(1)
                    if self.gate:
                        relay(r, o, ws, xp)
                    else:
                        relay(r, o)
                    c_f.release(1)
                    r_f.release(1)

    @staticmethod
    def _helper_core(*, cmd_f, res_f, htask, hs, sq, xp, hpost=None, hmix=None, hmx=None, hacc=None, hres=None, oh=None,
                     ist=None, hst=None, hk=None, hb=None, **placed):
        """The helper's program (a Worker's: ``_worker``): per command its task and its answer. hpost: hc, an hcu
        tile's mix after its answer (8 slots: the mix of the rows placed before it after the command's release, hmix, as
        hmx counts it: the main core's next command meanwhile); hacc: 16 slots, the accumulators of its partial
        rows; hres, oh: 8 slots, the one-hot panels; ist: ink, the column's states; hst, hk, hb: help_flag, the count of
        the model core's work, its kernel and buffer; placed: the pager's state words, the grid tables."""
        ha = [b for b in (hacc, hres, oh, ist, hst) if b is not None]  # (htask's arguments after xp)
        for _ in forever_():
            c = cmd_f.acquire(1)
            r = res_f.acquire(1)
            htask(c, r, hs, sq, xp, *ha)
            res_f.release(1)
            if hmix is not None:
                hpost(c, hmx)
            elif hpost is not None:
                hpost(c, xp)
            cmd_f.release(1)
            if hmix is not None:
                for _ in range_(hmx[0]):
                    hmix(hmx, hres)
            if hst is not None:
                for _ in range_(hst[0]):  # (the model core's work, K_HELP)
                    hk(hb, xp)

    def _page_parts(self) -> tuple[dict[int, list[Buffer]], dict[int, list[Buffer]], list[Lock], list]:
        """(paged formats) Per column the main core's state words and the column's page store, the helper's state words
        (placed buffers), the cores' wake locks and their page and request flows."""
        P, mr, hr = self.PREFIX, self.MAIN_ROW, self.HELPER_ROW
        pg_main, pg_help, locks, flows = {}, {}, [], []
        st_ty = np.ndarray[(paging.STATE_WORDS,), np.dtype[np.int32]]
        for c in range(COLS) if self.paged else ():
            mem, main, helper = Tile(c, 1), Tile(c, mr), Tile(c, hr)
            store = Buffer(np.ndarray[(self.pg_store[2] // 4,), np.dtype[np.int32]], tile=mem, name=f"{P}_pgstore{c}",
                           address=self.pg_store[1])
            pg_main[c] = [Buffer(st_ty, tile=main, name=f"{P}_pgst{c}_{mr}", address=PG_STATE), store]
            pg_help[c] = [Buffer(st_ty, tile=helper, name=f"{P}_pgst{c}_{hr}", address=PG_STATE)]
            locks += [Lock(main, lock_id=PG_WAKE, init=0, name=f"{P}_pgw{c}_{mr}"),
                      Lock(helper, lock_id=PG_WAKE, init=0, name=f"{P}_pgw{c}_{hr}")]
            for h, t in enumerate((main, helper)):
                flows += [paging.page_flow(mem, t, channel=self.pg_channels[h], stream_id=PG_PAGE_ID[h]),
                          paging.request_flow(t, mem, stream_id=PG_REQ_ID[h])]
        return pg_main, pg_help, locks, flows

    def _grids(self) -> dict[tuple[int, int], list[Buffer]]:
        """(``tables``) The gather tables: per core ((column, 0) the main core, (column, 1) the helper) two copies at
        TAB, used through their addresses only; a resident format's in them, else every table comes with its format's
        page."""
        if not self.tables:
            return {}
        P = self.PREFIX
        t_ty = np.ndarray[(TAB_BYTES // 4,), np.dtype[np.uint32]]
        res = [f for f in self.tables if f not in self.paged]
        init = [np.zeros(TAB_BYTES // 4, np.uint32) for _ in range(2)]
        if res:
            for i, tab in enumerate(table_copies(slot(res[0]).mmv_table(res[0]))):
                init[i][:tab.size] = tab
        return {(c, h): [Buffer(t_ty, tile=Tile(c, r), name=f"{P}_grid{c}_{r}{i}", address=self.tab[h][i] - 0x70000,
                                initial_value=init[i]) for i in range(2)]
                for c in range(COLS) for h, r in enumerate((self.MAIN_ROW, self.HELPER_ROW))}

    def sig8_addresses(self) -> list[int]:
        """(``sig8``) The sigmoid table's two copies in the helper's memory, as it reads them (none: the fp32 sigmoid)."""
        return [0x70000 + self.l1_8()[f"h_sig{i}"] for i in range(2)] if self.sig8 else []

    def _sig_tab(self, c: int) -> list[Buffer]:
        """(``sig8``) Column c's helper's copies of the sigmoid's table, read through their addresses."""
        words = kmath.SIGMOID.table_words()
        return [Buffer(np.ndarray[(words.size,), np.dtype[np.uint32]], name=f"{self.PREFIX}_hsig{c}_{i}",
                       tile=Tile(c, self.HELPER_ROW), address=a - 0x70000, initial_value=words)
                for i, a in enumerate(self.sig8_addresses())]

    def _act_tab(self, c: int) -> list[Buffer]:
        """(8 slots) Column c's helper's copies of the activation's table, read through their addresses."""
        if self.slots < 8:
            return []
        words = kmath.TABLES[self.act].table_words()
        at = [self.l1_8()["h_act"]] if self.tables else list(self._act8_at())
        return [Buffer(np.ndarray[(words.size,), np.dtype[np.uint32]], name=f"{self.PREFIX}_mact{c}_{i}",
                       tile=Tile(c, self.HELPER_ROW), address=a, initial_value=words) for i, a in enumerate(at)]

    def _place(self, module: Module, ws_bytes: int) -> None:
        """On the resolved design: the A FIFOs' memtile pools (``a_walk``), the L1 addresses of the cores' buffers and
        objects (8 slots: ``l1_8``; ``pin``: ``TAB_PIN``; the model cores': ``_pins``), the broadcasts' packet flows."""
        P, s8 = self.PREFIX, self.slots >= 8
        if self.a_walk:  # (the A FIFOs' memtile pools: one buffer a BD a side walks, ``a_depth``)
            walk_pools(module, {f"{P}_A{c}" for c in range(COLS)})
        at = self._pins()
        pools: dict[str, list[int]] = {}
        if s8 and self.tables:  # (``l1_8``)
            L = self.l1_8()
            for c in range(COLS):
                at |= {f"{P}_ws{c}": L["m_ws"], f"{P}_xs{c}": L["m_xs"], f"{P}_xp{c}": L["h_xp"], f"{P}_hres{c}": L["h_hres"],
                       f"{P}_hst{c}": L["h_hst"]}
                pools |= {f"{P}_a{c}__cons0": [L["m_a0"], L["m_a1"]], f"{P}_x{c}__cons0": [L[k] for k in ("m_x0", "m_x1") if k in L],
                          f"{P}_res{c}": [L["h_res"]]}
        elif self.pin:  # (the main core's A objects in regions 0 and 1 after its stack, the workspace after table copy 0
            # at region 2's start, the sum panels after it: ``TAB_PIN``)
            a0, a1 = self.stacks[0], 0x4000
            ws_at = TAB_PIN[0][0] - 0x70000 + TAB_BYTES
            assert a0 + self.tile_bytes <= a1 and a1 + self.tile_bytes <= ws_at - TAB_BYTES, (a0, a1, ws_at)
            assert ws_at + ws_bytes + self.xs_bytes <= TAB_PIN[0][1] - 0x70000, (ws_at, ws_bytes, self.xs_bytes)
            for c in range(COLS):
                at |= {f"{P}_ws{c}": ws_at, f"{P}_xs{c}": ws_at + ws_bytes}
                pools |= {f"{P}_a{c}__cons0": [a0, a1]}
        elif s8:  # (the workspace and the sum panels in the main core's regions 1, 2: the A buffers in regions 0, 3)
            at |= {f"{P}_ws{c}": WS8_AT for c in range(COLS)} | {f"{P}_xs{c}": WS8_AT + ws_bytes for c in range(COLS)}
            assert WS8_AT + ws_bytes + self.xs_bytes + self.tile_bytes + XB + 4 * 2 * C_LEN <= 0x10000
        if at or pools:
            pin_l1_buffers(module, fifo=lambda name, depth: pools.get(name), buffer=at.get)
        if self.bcast:  # (on the placed design: the placer takes a flow from a shim channel an ObjectFifo uses for a channel more)
            packet_flow(module, BC_ID, (BC_COL, 0), self.ENDPOINTS["X"][1],
                        [(c, r, X_CH) for c in range(COLS) for r in (self.MAIN_ROW, *self._x_rows())])
        if self.a_bcast and not s8:  # (placed: ``packet_flow``)
            pin_l1_buffers(module, fifo=lambda name, depth: None)
        for i, (c, d) in enumerate(self.a_bcast):
            packet_flow(module, AB_ID + i, (c, 0), self.ENDPOINTS["A"][1], [(c, 1, A_MT), (d, 1, A_MT)])

    WIN_BDS: ClassVar[dict[int, tuple[int, ...]]] = {WIN_MT_IN: (16, 17, 18), WIN_MT_OUT: (40, 41, 42)}  # (the memtile
    # BDs the static channels leave the window streams: an even channel's 10 .. 20, an odd one's 34 .. 44)

    def win_tasks(self, seq: object, col: int, region: object, meta: np.ndarray) -> None:
        """(16 slots) The memtile tasks of a K group's row windows (its metadata's ``M_WIN``) on column ``col``'s row tiles
        of the region (a window a tile of at most 16 rows, two of up to 32), each one BD over all of them: W_IN the windows the earlier
        groups wrote (after ML_DONE; a residual phase's first group: the residual's, after its last writer, ML_RES),
        W_OUT the group's own (then ML_DONE; a residual phase's last: ML_RES). A group that reads and writes them reads each window
        before it overwrites it (the helper's buffers run ahead), a residual phase's in place: its windows' rows of the
        residual [slot][H / 8] (``res_at``), [g 2][slot 16][r 8] of rows R t .. R t + 15 (R the tile's rows; past them
        the rows are zero, so that an overlapping window rewrites what it read). Pushed before the group's A reads: its
        first row tile waits for its windows, so an A read that a full queue holds the transaction on would never
        complete."""
        win = int(meta[M_WIN])
        R = max(self.rows[b.fmt] for b in region.blocks)
        assert all(8 <= self.rows[b.fmt] for b in region.blocks) and R <= 32, [b.fmt for b in region.blocks]
        nw = region.n_rt * WIN_FLOATS * (2 if R > 16 else 1)  # (a tile of more than 16 rows: two windows)
        if meta[M_FLAGS] & F_RESID:
            R, = {self.rows[b.fmt] for b in region.blocks}
            assert R <= 16, R
            at, dims = self.res_at, [(8, 1), (16, self.h8), (2, 8), (0, R)]
        else:
            assert 4 * nw <= self.rows_bytes, (region.n_rt, self.rows_bytes)
            at, dims = ROWS_AT, None
        done, res = (txn.mem_lock(ML_DONE), 1), (txn.mem_lock(ML_RES), 1)
        if win & W_IN:
            seq.mem_task(col, txn.MM2S, WIN_MT_OUT, self.WIN_BDS[WIN_MT_OUT],
                         txn.mem_bd_words(addr=at, nwords=nw, dims=dims, acquire=(*(res if win & W_HEAD else done), True)))
        if win & W_OUT:
            seq.mem_task(col, txn.S2MM, WIN_MT_IN, self.WIN_BDS[WIN_MT_IN],
                         txn.mem_bd_words(addr=at, nwords=nw, dims=dims, release=res if win & W_RES else done))

    def loadr_task(self, seq: object, col: int) -> None:
        """(16 slots) The memtile task that writes the residual from the main core's F_LOADR objects (``phases.loadr16``)
        into ``res_at``, after the last writer of the previous step's (ML_RES)."""
        res = (txn.mem_lock(ML_RES), 1)
        seq.mem_task(col, txn.S2MM, WIN_MT_IN, self.WIN_BDS[WIN_MT_IN],
                     txn.mem_bd_words(addr=self.res_at, nwords=16 * self.h8, acquire=(*res, True), release=res))

    def _windows(self, c: int, win_ty: type) -> list[Buffer]:
        """(16 slots) Column c's row windows (module docstring "Row windows (16 slots)"): the main core's two window-out buffers and
        the helper's two window-in buffers with their locks and BD chains, the memtile's rows buffer, the two flows (the
        memtile's tasks: the host's, ``win_tasks``). Returns the buffers the main core's ``collect`` takes."""
        P, f32 = self.PREFIX, np.dtype[np.float32]
        main, helper, mem = Tile(c, self.MAIN_ROW), Tile(c, self.HELPER_ROW), Tile(c, 1)
        wo, wi = Buffer(win_ty, tile=main, name=f"{P}_wo{c}"), Buffer(win_ty, tile=helper, name=f"{P}_wi{c}")
        oe, of_ = Lock(main, lock_id=L_WE, init=2, name=f"{P}_woe{c}"), Lock(main, lock_id=L_WF, init=0, name=f"{P}_wof{c}")
        ie, if_ = Lock(helper, lock_id=L_WE, init=2, name=f"{P}_wie{c}"), Lock(helper, lock_id=L_WF, init=0, name=f"{P}_wif{c}")
        f_out = Flow(main, mem, src_channel=1, dst_channel=WIN_MT_IN, name=f"{P}_wout{c}")
        f_in = Flow(mem, helper, src_channel=WIN_MT_OUT, dst_channel=0, name=f"{P}_win{c}")
        # (the memtile's buffers: the rows, the residual; the probe's tasks on the streams keep them, the host's BDs
        # alone do not)
        bufs = [Buffer(np.ndarray[(self.res_bytes // 4,), f32], tile=mem, name=f"{P}_mres{c}", address=self.res_at)]
        if self.rows_bytes:
            bufs.append(Buffer(np.ndarray[(self.rows_bytes // 4,), f32], tile=mem, name=f"{P}_rows{c}", address=ROWS_AT))
        self._win_probe.append((mem, f_out, f_in, bufs))
        self._flows += [f_out, f_in]
        self._locks += [oe, of_, ie, if_, Lock(mem, lock_id=ML_DONE, init=0, name=f"{P}_wml{c}"),
                        Lock(mem, lock_id=ML_RES, init=1, name=f"{P}_wmr{c}")]

        def part(i: int) -> TAP:
            return TAP((2 * WIN_FLOATS,), i * WIN_FLOATS, [WIN_FLOATS], [1])
        self._dmas += [TileDma(main, [DmaChannel(DMAChannelDir.MM2S, f_out.endpoint(main),
                                                 [Bd(wo, tap=part(i), acquires=[Acquire(of_)], releases=[Release(oe)])
                                                  for i in range(2)])]),
                       TileDma(helper, [DmaChannel(DMAChannelDir.S2MM, f_in.endpoint(helper),
                                                   [Bd(wi, tap=part(i), acquires=[Acquire(ie)], releases=[Release(if_)])
                                                    for i in range(2)])])]
        return [wo, wi]

    def check_endpoints(self, insts: np.ndarray) -> None:
        """Assert that aiecc gave every stream the shim channel ``ENDPOINTS`` names (the probe's queue pushes) and the
        memtiles' task-complete tokens ``txn.MEM_CONTROLLER_ID`` (16 slots: ``Sequence.mem_task`` waits for them)."""
        for name, f in txn.decode(insts):
            if name == "maskwrite32" and f["mask"] in (0x1F00, 0xFF00) and (f["addr"] >> 20) & 31 == 1:
                assert (f["value"] >> 8) & 0xFF == txn.MEM_CONTROLLER_ID, f
        queue = {reg: (d, ch) for d in (txn.S2MM, txn.MM2S) for ch, reg in enumerate(txn.QUEUE[d])}
        got = [(f["addr"] >> 25, *queue[f["addr"] & 0xFFFFF]) for name, f in txn.decode(insts)
               if name == "write32" and (f["addr"] & 0xFFFFF) in queue]
        want = [(c, *self.ENDPOINTS[s]) for s in "AXC" for c in range(COLS)]
        want += [(c, *self.ENDPOINTS["D"]) for c in self.d_cols]
        assert got == want, f"shim channels differ from ENDPOINTS: {got}"





@dataclass
class _Streams:
    """What a model's cores take of the shared design (``DecodeOverlayOperator._extra_workers``)."""

    p: str  # the kernel prefix
    a_ty: object
    x_ty: object
    c_ty: object
    r_ty: object  # an R object
    a_l1: list  # per column the A stream's L1 ObjectFifo (broadcast: a model core may consume it)
    x_l1: list
    m_fifos: list  # the main cores' M streams (msg)
    r_fifos: list  # the R streams to the main cores (relay)
    ws: list  # per column the main core's workspace and sum panels (``workspace``, xs: a model core may use the regions
    xs: list  # idle while its objects run; LENDS_WS)
    xp: list  # per column the helper's x panels (a model core may use them while its objects run)
    sq: list  # per column the input's sums of squares of a normed phase, the helper's (8 slots: in the HS8_ROW core's memory)
    x_kw: dict  # the arguments of a consumer's handle of x_l1

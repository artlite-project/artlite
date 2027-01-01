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

Map: ``DecodeOverlayOperator.__init__`` takes the configuration (features, formats, slots) and lays out the cores' L1
(``workspace``, ``l1_8``); ``get_kernel_src`` renders the main and helper cores' kernel source (``design.cc.jinja``,
whose header lists its parts, and ``gemv.render``) with the protocol's words (``protocol.consts``); ``get_design``
builds the array (the streams ``_Streams``, the memtiles' links, the model's cores: ``_extra_workers``) and the main and
helper cores' programs (``cores.OverlayCores``, whose docstring lists which state word counts which loop);
``pages.OverlayPages`` the paged code; ``win_tasks`` and ``loadr_task`` the host's memtile tasks (16 slots). The
protocol's words are set by the host (a phase's metadata: ``phases.groups``, the models' ``model.ModelOverlay``), by the
helper's ``hbegin`` (``design.hbegin.cc.jinja``: the main core's trip counts) and by each core's ``begin`` from another
core's object (the main core's: ``design.main.cc.jinja``; the model cores': their sources, which render how they skip
the main core's phases from ``phase_skip``, ``counts.PhaseSkip``).

MoE (``moe``: an MoE model's FFN; its transaction: ``qwen35.overlay``): the X stream is packet-switched (``XID``),
its shim channel also carrying control packets into the shim's own TileControl (``decode.route``); the decode's K groups
stop at ``max_k`` (2048), and the x / sum panels have one chunk more, the side chunk. Per layer:

- the input phase (F_NORM) has dedicated block kinds (the block word's B_*): the shared expert's gate / up (B_GU),
  the router's [hi, lo] rows (B_PAIR: their sums go out, fp32), the shared expert's gate (B_PAIR, B_KEEP: its logit
  stays in the state, S_SG);
- the route object (F_ROUTE: the 8 columns' logits as its payload): the helper routes (``decode.route``), the main core
  emits the control packets and the expert object's metadata (rbuf);
- the shared expert's down (G 2 row groups; F_WS: times the gate's sigmoid; its panels in the side chunk, M_XC0);
- the expert object (F_EXPERT, written by the column itself: its items, M_NT their A objects for the other cores): the
  main core's sub-phases (S_NSUB passes of the program's one pass body, which a phase runs once; S_NSUBC: each set up by
  the helper from the plan's templates, ``hsub``): per item and half, gate / up on the input phase's panels and 1 / rms
  (F_HOUT: its h as [h | h] strips in the hold buffer; rotated experts: the half's rotation object after its tiles, its
  last "tile", on which the helper rotates h in place, ``hrot``), down on two strips of the hold buffer in the side
  chunk (G 4 row groups: a tile's 4 blocks of R rows are separate rows; F_WS: the item's weights; F_ACCUM: into acc,
  fp32 [slot][hidden] in a model core's scratch, ``_acc``; F_ACC0 stores; F_EMITA: acc out, per 128 rows and slot);
  at 4 slots the page of a down's format of 16-row tiles collects its tiles where it has room (an entry of it, ``pgx``:
  ``downs``); at 8 the pages of every down's format hold its tiles' work past the collect (``dpages``);
- the combine (F_COMB): its input objects are, per slot and half of the column's residual slice, the 8 columns'
  partials of it, which the helper sums and adds into the residual (K_ACC); the residual then goes out (rotated
  inputs: as the next layer's copies, F_ROTE). A rotated design's routing is a page of the helper (``route_page``).

  A slot's partials are exact sums: every expert half's rows go onto the slot's grid (2^-14 of its rms' binade, from the
  input phase's 1 / rms, the same on every column) before they add into acc, and the combine sums the columns' (fp32)
  before it adds them into the residual, so that a slot's FFN output does not depend on how the union of the step's
  experts is dealt to the columns (``decode.route``), nor on the other slots of the step.

Designs of 8 slots (``slots=8``: a dense model, or Qwen4's MoE with hyper-connections): x per k block one panel of the
8 slots' single bfp16 rows (``gemv``'s "Designs of 8 slots"; the sum panels a hi and a lo panel each), an input object
of ``obj_k`` 256 k ([k block][slot 8][8] bf16; a strip of the helper's is a super-block), a norm-weight object over 16 of
them, a row tile's outputs [g][slot 8][r 8]. The residual goes out as the next input's x lies ([k block][slot SP][8]: a column's
whole rows in DDR, where a slot's objects scattered 16-byte rows, ~22 us a phase at S 8). L1 (the main core's own regions are its 4-slot design's at twice the
slots, but the residual): the main core's workspace holds the residual of slots 0 .. 3, the helper's memory that of 4
.. 7 (``hres``: the main core's south neighbour), the helper's scratch (its GEMV scratch and a K group's 16-k sums),
the sum of squares and the B operands of the 16-k sums (``ONEHOT``) lie in the core south of it (``HS8_ROW``: the
model's core there leaves it room), the main core's activation table in the helper's memory (``ACT8_AT``): the main core
holds a second X object, so that the next object comes in while the helper converts this one's strips (at 8 rows per k
block the objects double). With gather tables (paged formats, tiles of more than 16 rows) or hyper-connections (their
sigmoids take a table) every byte counts (``tight``): the cores' buffers pinned (``l1_8``), one X object (two with
hyper-connections, for their state objects: ``x_l1_depth``), one activation copy, smaller stacks (``STACK8``: the pages'
frames counted, ``operators.checks``), the residual's pitch 16 past a row.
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
carry it in (``model.ModelOverlay._write_loadr``: the helper copies each one's 4 windows into the main core's window-out buffers, the
memtile's ``loadr_task`` writes them), and a residual phase's windows are the residual's own rows, read and written back
in place by every group (a row tile's 16 rows from R t on: overlapping windows rewrite in order what they read); its
last group then stages the updated rows as F_EMITR's outputs (bf16 per slot).

Shared A objects (``a_bcast``): a fill on column c's A stream with a pair's packet id reaches the memtile of column c
and of the pair's other column, whose cores consume the objects as if their own shim had read them: one read of DDR
serves both. A stream's shim -> memtile segment is packet-switched for it (so that a memtile input takes two sources),
the memtile's A channel pinned (``A_MT``); past the memtiles nothing changes, and every other fill stays on its column
(the stream's own id). Two sources keep no order between them: a shared fill follows a sync that drained what the
columns' objects before it fed, the columns' next fills wait for it (``Sequence.wait_fills``): the flows never meet,
which the router cannot see (the design says so: ``shared_receivers``, ``array.route``). The shims between pass such a
stream by circuit connections, without an arbiter: the control packets' arbiter is theirs alone
(``decode.route.check_route``).

Broadcast inputs (``bcast``): a phase's [metadata object | x] are the same bytes for every column, and the cores of a column
take the same objects, so one shim (``BC_COL``) reads them once for all (a fill with the packet id ``BC_ID``): a packet flow to
every column's X consumers, on the channels the X objects of a column (residual slices, a model core's objects) reach from their
memtile, packet-switched past it too. Their flows share receivers, whose links the router shares only with
``shared_receivers`` (arbiters held across switchboxes): they never overlap here, each broadcast comes after a sync on
the drains of what ran before. Only a step's first phase comes after local objects with no drains in between: its inputs
stay per column (``ModelOverlay.input_fills``).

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
was created, or the NPU may have powered down).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from ml_dtypes import bfloat16

from .. import txn
from ..array.model import MemType, Module
from ..formats import FORMATS, TAB, TAB_BYTES, gu_window, slot
from ..formats.common import table_copies
from ..iron import (
    MM2S,
    S2MM,
    Bd,
    Buffer,
    DmaChannel,
    Flow,
    Kernel,
    Lock,
    ObjectFifo,
    ObjectFifoHandle,
    PacketFlow,
    Program,
    Runtime,
    RuntimeData,
    TileDma,
    Worker,
)
from ..iron.device import Tile
from ..iron.objectfifo import ObjectFifoLink
from ..iron.taplib import TensorAccessPattern as TAP
from ..iron.types import array
from ..operators import kmath, templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.design import COLS, linear_tap, packet_flow
from ..operators.kernel_source import kernel_prefix
from ..operators.l1_layout import pin_l1_buffers, walk_pools
from ..operators.util import Attr, regions
from ..operators.words import Kind
from ..overlay import Sequence
from . import counts, gemv, protocol
from . import route as moe_k
from .cores import OverlayCores, named_worker
from .image import Region, TileImage
from .pages import HELPER_BDS, OverlayPages
from .protocol import (
    A_MT,
    AB_ID,
    AID,
    BC_COL,
    BC_ID,
    BIAS,
    BIAS_STATE,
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
    M_WIN,
    MAX_K,
    META,
    MOE,
    MOE8_STATE,
    MOE_STATE,
    NBLK,
    NORM_K,
    PHASE,
    POST_K,
    POST_STATE,
    PT_STATE,
    QT_STATE,
    ROT_STATE,
    RPOST,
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
    X_CH,
    XB,
    XC_ID,
    XID,
    XMETA,
    XPAY,
    items_at,
    max_k_of,
)
from .qsa import kernel_consts as qsa_kernel_consts

if TYPE_CHECKING:
    from .attn import Attn
    from .attn256 import AttnShape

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
# room of a second X object (``ACT8_PAGED``: the second one under the pager's state, a paged design not ``tight``)
ACT8_AT = (0x0800, 0xF9C0)
ACT8_PAGED = (0x0800, 0xF980)
# (``tight``: ``l1_8``) the main core's gather table copies in regions 1 (its workspace after it) and 3, the
# helper's in regions 0 and 3 (its scratch is in the core south of it)
TAB8 = ((0x74000, 0x7F780), (0x70400, 0x7F780))
# (an MoE design of qtails, Inkling's: ``_pins``) the main core's A objects in regions 0 and 1, its workspace and sum
# panels in regions 2 and 3: the DMA writing the next tile meets neither them nor the tile the GEMV reads. The addresses:
# where a gather table's copies go (region 2's start, region 3; none of Inkling's formats has a table)
TAB_PIN = ((0x78000, 0x7F780), TAB[1])
STACK8 = (1536, 1024)  # (``tight``) the main and helper cores' stacks (their deepest calls, pages included)
MT_BYTES = 0x80000  # a memtile's bytes
A_WALK = 63  # (``a_walk``) the A FIFO's objects at most: its locks' largest value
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


class DecodeOverlayOperator(OverlayPages, OverlayCores, ArtcOperator):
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
    if TYPE_CHECKING:  # (an attribute of the subclasses that have attention cores, for the type checker alone)

        @property
        def attn(self) -> Attn | AttnShape | None: ...

    # (a GEMV dispatcher of core half H, ``gemv``'s ``{p}_mmv<H>``, calls its pages' entries ``{p}_pgf<H>_<format>``
    # through pointers: they are on its stack)
    INDIRECT_CALLS = ((r"_mmv_[0-9a-f]{8}ILi([01])E", r"_pgf\1_"),)
    A_DEPTH, X_DEPTH = 8, 2  # memtile objects of the A and X streams
    # (the A stream's L1 objects: the main core's, 3 in a design of 16 slots, whose tile loop holds two: ``tiles16``;
    # A_FWD, the forward's own depth, differs where a model core holds two of them at once: a consumer's depth then
    # counts as given, ``iron.split``, not its largest acquire + 1)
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
    BD_COUNT: dict[str, int] = {}  # noqa: RUF012  # (``overlay.Sequence``'s; an instance sets its own)
    PACKET: dict[str, int] = {}  # noqa: RUF012  # (as BD_COUNT)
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
    COMPACT: tuple[str, ...] = ()  # formats whose GEMV kernels trade cycles for code (``gemv.render(compact=)``)
    # formats that share a code page where all of them are paged (``pages``: a page and its memtile BDs fewer, no page
    # loads between them)
    PAGE_GROUPS: ClassVar[tuple[tuple[str, ...], ...]] = ()

    def __init__(self, *, hidden: int, rows: dict[str, int], tile_bytes: int, eps: float, nsb: int,
                 act: str = "silu", post: bool = False, pli: bool = False, packed: bool = False, tok: bool = False,
                 gate_up: tuple[tuple[int, int], ...] = (), paged: tuple[str, ...] = (), moe: tuple[int, int] | None = None,
                 max_k: int = MAX_K, slots: int = SLOTS, bcast: bool = False, rows_bytes: int = 0,
                 a_bcast: tuple[tuple[int, int], ...] = (), pairs: bool = False,
                 tails: bool = False, tail_pairs: bool = False, gating: str = "softmax", shared_gate: bool = True,
                 rot: bool = False, norm_objs: bool = True, rg: bool = False, states: bool = False, units: int = 0,
                 situ: tuple[float, float] = (4.0, 25.0), qtails: bool = False, hc: int = 0, qsa: int = 0,
                 tall: tuple[str, ...] = (), downs: tuple[tuple[str, bool], ...] = (),
                 hcu: tuple[str, ...] = (), bias: bool = False, scale: float = 1.0, width: int = 0, parts: int = 1,
                 clip: float = 0.0, row_bias: bool = False):
        """act: the gate/up activation ("silu", "gelu": its tanh form, "gelu_erf"; "gelu_quick": x sigmoid(1.702 x); "situ":
        Inkling's experts' b tanh(g / b) sigmoid(g) lb tanh(u / lb), (b, lb) = ``situ``: ``kmath.situ``); post: post-norm residual updates (F_POST, F_VOUT); pli: the
        F_PLI epilogue (gelu(y) times per-layer inputs); packed: the phases' inputs hold the step's slots only
        (``packed_slots``), not 4; tok: token objects (F_TOK: the main cores skip an attention's cache objects by the
        count of its token, M_NASKIP < 0; ``post`` designs have them); gate_up: the rows per tile of the gate / up blocks,
        their gate rows' and up rows' (0: one format; ``decode.image.TileImage.gate_up_tiles``); paged: formats whose
        kernels are code pages (module docstring); moe: (experts, experts used per token) of the MoE layers' phases (module
        docstring "MoE": the X stream packet-switched, the router's blocks, row-group tiles, the expert's sub-phases, the
        combine; gating: the routing's weights, "softmax" or "sigmoid", ``decode.route``, bias, scale: its experts chosen
        with a bias, their weights times a scale; shared_gate: the shared expert's sigmoid gate, S_SG); max_k: the K of a
        phase's group at most (its x panels in the helper's memory; moe: one more chunk, the side chunk); slots: the token
        slots of a step (``gemv``'s x panels; 8: module docstring "Designs of 8 slots"); bcast: phase inputs on one broadcast stream (module docstring "Broadcast inputs"); a_bcast: pairs of columns
        (c, d): a fill of column c's A stream with the packet id AB_ID + i (i: the pair's index) reaches both columns'
        memtiles, the same objects in both columns (module docstring "Shared A objects"); pairs: a dense design's blocks
        of plane pairs (B_PAIR: an F32 matrix's [hi, lo] rows, their sums out as fp32; an MoE design has them anyway);
        tails: phases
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
        (``decode.route.render(units=)``: Inkling's; the gate / up sub-phases scaled by the item's gscale, F_WS); qtails:
        phases of ``decode.image.Region.qt`` regions (B_QT blocks: row tiles in tail-last groups sharing a tail tile, run
        as row groups; their input's last chunk the tail's super-blocks repeated, ``hinput``; a states design's, row-group
        tiles of every format); hc: the streams of a hyper-connections residual (``decode.hc``: its phases on fp32 states, a
        states design without Inkling's residual stream step, ``protocol.HC``); qsa: (hc) the dims of QSA's pooled index
        keys (``decode.qsa``: the helper's ``hidx``, on a page of its own after the Engram's); tall: (moe) formats of tiles of
        more than 16 rows that only plain row tiles take (a screened head's plane: no gate / up, no expert down, no row
        groups): the narrow frame reads such a tile's rows as two blocks of 16, where any other format of more than 16
        rows makes the design wide (the downs' row groups of 32, ``acc32``);
        downs: (moe) the formats of the experts' downs and whether their sub-phases' templates hold one block of 16 k rows
        (``moe.image.expert_downs``): 4 slots, where all of them are paged: the pages of such formats of 16-row tiles
        collect a down's tiles (the main core's second entry, ``pgx``: code that the resident core has no room for), if
        there is room for it (``paging.link``'s ``optional``); 8 slots: the pages of these formats (none given: every
        format's) add a down tile into acc (``dpages``); a qtails design: the stores of a down tile's rows (``qacc``);
        hcu: (hc, 8 slots) the formats of the hcu phases' tiles (``decode.hc``'s "hcu_<m>" regions: their pages mix such
        tiles' rows, ``pgm_pages``; none given: every format); width: the model's hidden size where ``hidden`` pads it
        to whole residual slices (gpt-oss: 2880 in 3072: zeros past it in x, in the residual and in the combine's
        objects, not in acc, whose rows are ``width`` long); parts: (moe) the parts of an expert half's channels, each a
        gate / up and a down sub-phase of at most OBJ_K channels (gpt-oss: 3 of 480); clip: (moe, a gated unit of
        gpt-oss's) the gate rows at most ``clip`` before ``act``, the up rows clamped to +-``clip``, then + 1; row_bias:
        (moe) phases whose tiles end in their rows' biases, and a residual phase's biases in an earlier phase's
        norm-weight object (``protocol.BIAS``)."""
        assert slots in (4, 8, 16) and (slots == 4 or not (post or pli or tok)) and (slots <= 8 or not moe), slots
        assert not (moe and slots == 8) or hc, "MoE designs of 8 slots: hyper-connections (Qwen4's)"
        self.split = any(up for _, up in gate_up)  # (gate / up blocks of two formats)
        assert slots != 16 or not (rot or states or self.split or pairs or tails or qtails or rg or units), \
            "designs of 16 slots: dense, plain features (``decode.design``'s \"Designs of 16 slots\")"
        assert gate_up or qtails or rot, "the rows per tile of the gate / up blocks"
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
        self.row_bias = row_bias
        self.state_kinds += (BIAS_STATE,) if row_bias else ()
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
                     *([INK, EGRP] if self.ink else []), *([HC] if hc else []), *([BIAS] if row_bias else []))
        self.shared_receivers = False
        self.slots, self.bcast = slots, bcast
        assert not (bcast and moe) and (slots >= 8 or not bcast), "bcast: designs of 8 slots (placed: ``pin_l1_buffers``)"
        self.lanes, self.ls = (2, 8) if slots == 16 else (1, slots)  # (16 slots: two lanes of 8, ``gemv.render(lanes=)``)
        assert rows_bytes % (4 * WIN_FLOATS) == 0 and (slots == 16 or not rows_bytes) and ROWS_AT + rows_bytes <= 0x70000
        self.rows_bytes = rows_bytes  # (16 slots: the memtile's rows buffer of the row windows, module docstring)
        # (16 slots: the residual in the memtile after it, [slot 16][H / 8] fp32 and a row tile's overreach)
        self.res_at, self.res_bytes = ROWS_AT + rows_bytes, (16 * 4 * hidden // COLS + 64 if slots == 16 else 0)
        assert self.res_at + self.res_bytes <= 0x70000
        if bcast:
            self.PACKET, self.shared_receivers = {"X": XID}, True  # (module docstring)
        self.obj_k = XPAY // (2 * slots)  # (k of an input object)
        self.nx_per_norm = NORM_K // self.obj_k  # (input objects per norm-weight object)
        self.chunk = gemv.Chunk(nsb, self.ls)  # (a lane's)
        self.moe = moe is not None
        assert not qtails or states, "qtails: states designs (the longer state: QT_STATE)"
        self.qtails = qtails
        self.pin = bool(qtails and moe)  # (the main core's L1 pinned: ``TAB_PIN``, ``_pins``)
        self.rg = rg or self.moe or qtails  # (row-group tiles; qtails: a group's tail tile, its yt blocks)
        self.pairs = pairs
        self.experts, self.top = moe or (0, 0)
        self.chains = moe_k.chains(slots, self.top)  # (of a column's items: ``decode.route``)
        assert max_k % self.chunk.k == 0 and max_k <= max_k_of(slots), (max_k, slots)
        self.max_k = max_k
        self.max_g = max_k // self.chunk.k + int(self.moe)  # K chunks of a phase's group (moe: and the side chunk)
        # (a column's residual slice in whole C objects: bf16, or fp32 in a states design, ``protocol.F_STATES``)
        assert hidden % (COLS * C_LEN // (2 if states else 1)) == 0 and (hidden <= max_k or slots == 16)
        assert not moe or not (post or pli) and act in ("silu", "situ", "gelu_quick") and nsb == 4
        self.width = width or hidden
        assert self.width == hidden or (moe and slots == 4 and hidden - hidden // COLS < self.width < hidden
                                        and self.width % 32 == 0), (width, hidden)
        assert parts == 1 or (moe and slots == 4 and not (units or hc or rot)), parts
        assert not (clip or row_bias) or (moe and slots == 4 and not (qtails or rot or states)), (clip, row_bias)
        self.parts, self.clip = parts, clip
        self.gating, self.shared_gate, self.bias, self.scale = gating, shared_gate, bias, scale
        assert not units or (moe and qtails), "units: an MoE design's of qtails (Inkling's)"
        self.units, self.situ = units, situ
        assert all(gemv.tile_rows_of(f, tile_bytes, nsb, bias=row_bias) == r for f, r in rows.items()), rows
        assert all(gemv.supported(f, nsb) for f in rows), (rows, nsb)
        assert act in ("silu", "gelu", "gelu_erf", "gelu_quick", "situ") and (not pli or act == "gelu") and \
            (act != "situ" or (qtails and moe))
        assert not post or packed, "post: packed designs"
        self.hidden, self.rows, self.tile_bytes, self.eps = hidden, dict(sorted(rows.items())), tile_bytes, eps
        self.act, self.post, self.pli, self.packed, self.tok, self.gate_up = act, post, pli, packed, tok or post, gate_up
        self.paged = tuple(sorted(paged))
        assert set(self.paged) <= set(rows), (paged, rows)
        # (the code pages of the paged formats in page-id order: a group of PAGE_GROUPS whose formats are all paged
        # shares one page, and every other format gets a separate page)
        groups = [tuple(sorted(g)) for g in self.PAGE_GROUPS if set(g) <= set(self.paged)]
        self.pages = tuple(sorted(groups + [(f,) for f in self.paged if not any(f in g for g in groups)]))
        if self.pg_split and len(self.pages) + self.helper_pages > HELPER_BDS and \
                {("BFP16",), ("Q8_0",)} <= set(self.pages):  # (more pages than the helpers' memtile BDs: BFP16 and
            # Q8_0, the two smallest, share a page: Qwen4-35B-A3B-GSQ-RCO's 13 formats)
            self.pages = tuple(sorted(set(self.pages) - {("BFP16",), ("Q8_0",)} | {("BFP16", "Q8_0")}))
        # (the formats with a gather table: one table slot per core, TAB; a resident format's table resident, else every
        # one in its format's page)
        self.tables = [f for f in self.rows if slot(f).mmv_table(f) is not None]
        # (the tables' copies per core half)
        assert slots != 16 or not self.tables, "designs of 16 slots: formats without gather tables"
        # (8 slots with gather tables or with hyper-connections: L1 pinned byte by byte, ``l1_8``)
        self.tight = slots == 8 and bool(self.tables or hc)
        self.tab = TAB8 if self.tight else TAB_PIN if self.pin else TAB
        self.stacks = STACK8 if self.tight else (self.STACK, self.HELPER_STACK)  # (main, helper)
        assert len([f for f in self.tables if f not in self.paged]) <= 1 and \
            (set(self.tables) <= set(self.paged) or len(self.tables) == 1), (self.tables, self.paged)
        assert not any(set(g) & set(self.tables) for g in self.pages if len(g) > 1), self.pages  # (a page's table slot)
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
        # (4 slots: the downs' formats whose pages collect their tiles: narrow designs' paged formats of 16-row tiles, a
        # page each; none beside a resident down format, at whose tiles the slot still holds another format's page)
        self.xpages = tuple(sorted(f for f, whole in downs if whole
                                   and moe and slots == 4 and not (self.wide or qtails or rot)
                                   and rows[f] == 16 and (f,) in self.pages
                                   and all(x in self.paged for x, _ in downs)))
        self.odd_downs = qtails and any(rows[f] % 8 for f, _ in downs)  # (``qacc``: tiles of 12 or 13 rows)
        # (an MoE design of 8 slots) The pages with a down's format, whose entries add a down tile into acc (``pga`` and, the
        # helper's, ``pha``: no code of it is resident): (the page, its down tiles' rows, whether they are blocks of 16
        # rows at 16-aligned rows: ``xacc``, else ``dacc``)
        self.dpages: tuple[tuple[tuple[str, ...], int, bool], ...] = ()
        if moe and slots == 8:
            whole = dict(downs) or dict.fromkeys(self.paged, False)
            assert set(whole) <= set(self.paged), (downs, self.paged)
            for g in self.pages:
                kinds = {(rows[f], whole[f] and rows[f] == 16) for f in g if f in whole and f not in self.tall}
                assert len(kinds) <= 1, (g, kinds)
                self.dpages += tuple((g, *k) for k in kinds)
        assert set(hcu) <= set(paged), (hcu, paged)
        self.hcu = tuple(sorted(hcu))
        self.yt = (128 if self.wide else 64) * slots // 4  # (floats of a row tile's outputs)
        # (floats of the helper's partial rows: [g][slot][r] of its row groups of a tile in the super-block split, 4 at 4
        # slots, the formats' at 8, or half a row-split's)
        wide_r = max([r for f, r in rows.items() if r > 16 and f not in self.rowsplit], default=0)
        self.yn = self.lanes * ((8 * self.ls * (4 if slots == 4 else -(-wide_r // 8))) if wide_r else gemv.y_floats(self.ls))
        self.yb = self.yt  # (floats of a tile's row block: 16 rows [g 2][slot][r], 32 rows [g 4][slot][r])
        if self.rg:  # (row groups: a tile's 4 blocks, the helper's two; an MoE design's tiles of more than 16 rows: blocks of
            # 32 rows; 8 slots: blocks of 16 rows [g 2][slot 8][r 8])
            assert self.moe or not self.wide, "row groups: tiles of 16 rows at most (but an MoE design's)"
            assert slots == 4 or not (self.wide or qtails), "row groups of 8 slots: narrow designs"
            self.yb = (128 if self.wide else 64) * slots // 4
            self.yt, self.yn = 4 * self.yb, 2 * self.yb
            if qtails:  # (B_G8 tiles: 8 row groups, the helper's 4)
                self.yt, self.yn = 8 * self.yb, 4 * self.yb
        if self.moe:
            self.PACKET, self.BD_COUNT = {"X": XID}, {"A": 3}  # (shim BD 3: the experts' tasks, ``moe``)
        self.a_bcast = a_bcast
        if a_bcast:
            self.PACKET, self.shared_receivers = self.PACKET | {"A": AID}, True
        if self.a_walk:
            self.A_DEPTH = self.a_depth()
        self.ablate: tuple[str, ...] = ()  # (a timing build: work compiled out, results wrong; "strip": the input strips,
        # "rot": the rotations' rounds)
        self.h8 = hidden // COLS
        # (moe) the combine's objects per slot: halves of the residual slice (8 columns' fp32 partials within XPAY), or
        # thirds (Inkling's slice of 288, gpt-oss's of 384)
        self.cparts = 2 if self.h8 % 256 == 0 else 3
        assert not row_bias or not (self.wide or self.tall), "row_bias: tiles of 16 rows at most (yt's blocks)"
        assert not moe or self.h8 % (32 * self.cparts) == 0, self.h8
        # (fp32 per slot: the window adds reach 32 past a row's 16-aligned base, 16 past the row's end; ``tight``:
        # just that, ``l1_8``)
        self.res_pitch = -(-(self.h8 + (16 if self.tight else 32)) // 16) * 16
        self.res_slots = 0 if slots == 16 else min(slots, 4)  # (the slots of the residual in the main core's workspace;
        # the others' in hres; 16 slots: in the memtile)
        self.compact = hc and (slots == 8 or self.wide)  # (the main core's program memory, which its format pages need:
        # the cores' control code for size; the kernels are compiled apart and keep their schedules)
        if hc and slots == 8:  # (Q6_K's compact kernels, 544 B less of its page, ~7% more cycles on the few Q6_K tiles
            # (the streams' ups); Q5_K's qh masks loop compact, 144 B less, ~6 cycles more a call, and its tables, 240 B
            # less, ~100 cycles more a half tile: its step waits for the tiles' DMA either way)
            self.COMPACT = (*self.COMPACT, "Q6_K", "Q5_K.qh", "Q5_K.tab")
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
        """(moe) The expert object's plan in the helper's memory (``l1_8``: ``tight``, the main core's room), else in the
        workspace: only the helper reads and writes it (``hexpert``)."""
        return bool(self.moe) and self.tight

    @property
    def plan_bytes(self) -> int:
        """(moe) The expert object's plan (``moe_k.plan_layout``)."""
        return 4 * moe_k.plan_layout(self.units, self.chains, self.parts)[2]

    @property
    def x_l1_depth(self) -> int:
        """The main core's X objects: two in a design of 8 slots (the next object comes in while the helper converts this
        one's strips), a ``tight`` one (``l1_8``: its room) or of 16 slots (the room of its third A object:
        ``tiles16``); two in a states design (its fp32 state objects: the next one's 4.3 KB come in while the helper
        mixes this one, ``hsacc``)."""
        return 2 if (self.slots == 8 and not self.tight) or self.states else 1

    @property
    def sig8(self) -> bool:
        """(hc) The helper's sigmoids of an hcu (its mix, ``htmix``, and the silu of its states, ``hcu8``) through the
        sigmoid's table (``kmath.act_vec``: ~40 cycles a 32-lane call, the fp32 sigmoid's ~240; ~1.5e-5 absolute error on
        average, 1.2e-4 at most), its two copies in the helper's memory (``l1_8``): a ``tight`` one."""
        return bool(self.hc) and self.tight

    def l1_8(self) -> dict[str, int]:
        """(``tight``) The pinned buffers (local addresses) of the main core (``m_*``): the workspace
        after table copy 0, which starts region 1 (its scratch in region 2), and the sum panels after it (table copy 1
        ends region 3; ``array.alloc`` places the A and X objects: room for one of each in region 0 after the stack, for
        the others after the sum panels); of the helper (``h_*``): table copy 0 after its stack, the x panels, slots
        4 .. 7's residual (``hres``), its partial rows (one object), the activation table (one copy, the main core
        gathers it twice), ``hst`` and (moe) the expert object's plan (``plan_h``), (hc) the sigmoid's table copy 0
        (``sig8``), its copy 1 and table copy 1 at region 3's end (its scratch is in the core south of it:
        ``HS8_ROW``). The rest (statics, C and command objects) goes into the gaps: no room is left for a second X
        object in other designs or for a second table copy (``x_l1_depth``, ``act8_addresses``)."""
        W, (mt, ht) = self.workspace(), self.tab

        def up(n: int) -> int:
            return -(-n // 64) * 64

        out = {"m_ws": mt[0] - 0x70000 + TAB_BYTES}
        # (the A and X objects after the sum panels in region 3: a tile's reads apart from the scratch's in region 2)
        out["m_xs"] = max(out["m_ws"] + W["size"], 0xC000 - up(self.xs_bytes))
        tile, end = up(self.tile_bytes), out["m_xs"] + up(self.xs_bytes)
        assert self.stacks[0] + tile + XB + 4 * 2 * C_LEN <= mt[0] - 0x70000, out  # (and the C and command objects)
        assert end + tile + (self.x_l1_depth - 1) * XB <= mt[1] - 0x70000, out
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
        0x40000), ``tight``: its one copy twice (``l1_8``)."""
        if self.slots == 4:
            return [0, 0]
        return [0x40000 + self.l1_8()["h_act"]] * 2 if self.tight else [0x40000 + a for a in self._act8_at()]

    def _act8_at(self) -> tuple[int, int]:
        """(8 slots, not ``tight``) The activation table's copies in the helper's memory."""
        return ACT8_PAGED if self.paged else ACT8_AT

    def res8_addresses(self) -> list[int]:
        """(``tight``) The helper's partial rows (its one RES object, ``l1_8``) as the main core and the
        helper read them (a down tile's blocks: ``xacc``, ``dacc``); else none."""
        if not self.tight:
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

    @property
    def gu_window(self) -> int:
        """The outputs of a window of the gate / up tiles of one format (``decode.image.gate_up_rows``: gate rows, then
        their up rows), 0: windows of both sizes."""
        w = {gu_window(r) for r, r2 in self.gate_up if not r2}
        return w.pop() if len(w) == 1 else 0

    @property
    def gu_shift(self) -> bool:
        """Gate / up tiles whose rows are no whole blocks of 8 outputs (``gate_up``: a block may end in the next tile)."""
        return any(r % 8 for rs in self.gate_up for r in rs)

    def workspace(self) -> dict[str, int]:
        """Byte offsets of the main core's workspace regions (and "size")."""
        S = self.slots
        sizes = [("st", 4 * self.st_words), ("res", 4 * self.res_slots * self.res_pitch), ("inv", 4 * 8 * S),
                 ("yt", 4 * self.yt), ("stg", 2 * (2 * S + (2 if self.rot and S == 8 else 0)) * C_LEN),  # (rot, 8 slots:
                 # a rotated copy's group after its two partial sums objects, ``rote``)
                 ("gs", 4 * 8 * S),  # (the gate / up rows of an output block that ends in the next tile, ``gate_up``)
                 ("scr", gemv.scr_bytes(self.ls))]
        if self.post:
            sizes += [("pend", 4 * S * self.res_pitch), ("ivv", 4 * 32)]
        if self.pli:  # ([g 4][slot][r 8] bf16: p, then pli; e; [slot][8] fp32 sums, then the slots' 1 / rms(p) [slot][r 8]
            # bf16 hi | lo; a rotated design's: the column's weights, bf16 hi [32] | lo [32], ``wpupd``)
            sizes += [("pli", 2 * 2 * 4 * S * 8 + 4 * 32 + (128 if self.rot else 0))]
        if self.moe:  # (the slots' scales of F_WS ([slot][8] fp32), the hold buffer ([h | h] of a half: [k block][slot][8]
            # bf16; 8 slots: [h]), the routing's C objects (control packets, the expert object's metadata and items), the
            # expert object's plan, unless the helper keeps it: ``plan_h``)
            sizes += [("wsc", 4 * 8 * S), ("hold", 2 * S * self.obj_k),
                      ("rbuf", 2 * C_LEN * moe_k.rbuf_objects(self.chains))]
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

    def phase_skip(self, *, states: bool = False, expert: bool = False) -> counts.PhaseSkip:
        """How the design's model cores take the main core's phases (``counts.PhaseSkip``: its slots, packed inputs,
        norm-weight objects and post headers); ``states``: the core skips F_STATES and F_INK phases too (an ink design's
        attention), ``expert``: an expert object's A objects are its chain head's (M_NTH)."""
        return counts.PhaseSkip(slots=self.slots, packed=self.packed, npn=self.nx_per_norm, post=self.post,
                                states=states, expert=expert, moe=self.moe,
                                flags=protocol.consts(ink=True) if states else {})

    def get_kernel_src(self) -> str:
        p = self.pfx
        consts = protocol.consts(rpost=self.rot and self.post, ink=self.ink, hc=bool(self.hc), bias=self.row_bias)
        fmts = list(self.rows)
        assert not self.xh or self.obj_k * 2 * self.slots // 4 == self.chunk.k
        L, ch = self.lanes, self.chunk
        # (16 slots: the x panels [core half][chunk][lane][half a chunk's], the sum panels [chunk][lane], yt [lane][...])
        src = gemv.render(f"{p}m", fmts, tile_bytes=self.tile_bytes, nsb=ch.nsb, paged=self.paged,
                          pg=self._page_spec() if self.paged else None, rg=self.rg, yb=self.yb, slots=self.ls,
                          tab=self.tab, rg_all=self.qtails, compact=self.COMPACT, pages=self.pages,
                          lanes=(L, ch.xp // 2 if self.xh else ch.xp, ch.xs, self.yn // L) if L > 1 else None,
                          small_stack=self.stacks == STACK8, bias=self.row_bias)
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
                                 HW=self.width, PARTS=self.parts, clip=self.clip, row_bias=self.row_bias, TILE=self.tile_bytes,
                                 ACC_AT=self.ACC_AT, ACC8_AT=self.ACC8_AT,
                                 PLAN_AT=0x70000 + self.l1_8()["h_plan"] if self.plan_h else 0, SIG8=self.sig8_addresses(),
                                 RES_PITCH=self.res_pitch, eps=repr(self.eps), ple_eps=repr(self.eps * self.hidden),
                                 META=META, C_LEN=C_LEN, NBLK=NBLK,
                                 SLOTS=self.slots, LANES=L, LS=self.ls, T_LANE=self.max_k // 128 * 64 if L > 1 else 0,
                                 W_IN=W_IN, W_OUT=W_OUT, W_RES=W_RES, L_WE=L_WE, L_WF=L_WF, WIN_FLOATS=WIN_FLOATS,
                                 B_TWO=gemv.B_TWO,
                                 XPAY=XPAY, OBJ_K=self.obj_k, NX_PER_NORM=self.nx_per_norm,
                                 IN_SP=counts.input_sp(self.slots).c(),
                                 IN_LPER=counts.input_lper(packed=self.packed, slots=self.slots, moe=self.moe,
                                                           sp=counts.local("sp")).c(),
                                 RES_SLOTS=self.res_slots, wide=self.wide, tall=self.tall, gv=Attr(gv),
                                 rows=list(self.rows.items()), fid={n: f.fid for n, f in FORMATS.items()}, xpages=self.xpages, dpages=self.dpages,
                                 rtab=[{FORMATS[f].fid: r for f, r in self.rows.items()}.get(i, 0)
                                       for i in range(max(FORMATS[f].fid for f in self.rows) + 1)],
                                 rowsplit=bool(self.rowsplit), rows_split=self.rowsplit,
                                 helper_y=[(f, gemv.helper_y(f, self.chunk.nsb)) for f in self.rowsplit
                                           if gemv.helper_y(f, self.chunk.nsb)],
                                 YT=self.yt, YB=self.yb, YN=self.yn, act=self.act, post=self.post, pli=self.pli, tok=self.tok,
                                 gate_up=self.gate_up, gu_shift=self.gu_shift, GU_W=self.gu_window,
                                 split=self.split,
                                 POST_K=POST_K, xh=self.xh,
                                 tails=self.tails, tail_pairs=self.tail_pairs, qtails=self.qtails,
                                 odd_downs=self.odd_downs,
                                 keep_sg=self.shared_gate or not self.qtails,  # (B_KEEP: a shared expert's gate)
                                 COLS=COLS, paged=bool(self.paged),
                                 packed=self.packed, MAX_K=MAX_K, ablate=self.ablate, ACT8=self.act8_addresses(),
                                 RES8=self.res8_addresses(),
                                 moe=self.moe, pairs=self.pairs, gate=self.gate, help_flag=self.help_flag, help_word=self.help_word,
                                 rot=self.rot, norm_objs=self.norm_objs, ROT_OBJ=ROT_OBJ, ROT_W=ROT_OBJ - 2 * ROT_GROUP,
                                 rg=self.rg, hdr=self.post and not self.rot, RWP_AT=RWP_AT, RWS_AT=RWS_AT, RPL_AT=RPL_AT,
                                 states=self.states, ink=self.ink, hc=self.hc, qsa=self.qsa, units=self.units,
                                 QSA=Attr(qsa_kernel_consts(self.qsa, self.slots, self.attn.seg) if self.qsa else {}),
                                 HSHM=self.HSHM,
                                 CPARTS=self.cparts,
                                 situ=self.situ,
                                 ink_page=self.ink_page, hc_page=self.hc_page, hcs_page=self.hcs_page,
                                 pgm_pages=self.pgm_pages, pgh_pages=self.pgh_pages, entry=self.entry_index,
                                 att_page=self.att_page, pg_pairs=self.pg_pairs, INK_STATES=INK_STATES,
                                 INK_BANKS=INK_BANKS, BLEND_OBJECTS=BLEND_OBJECTS,
                                 paged_pages=[(g, sorted({self.rows[f] for f in g})) for g in self.pages],
                                 ink_plain=self.INK_PLAIN,
                                 **self._moe_vars(p, consts), **consts)

    def _x_payloads(self, p: str) -> tuple[str, tuple[str, ...]]:
        """The X object's payloads of a layout of their own: their types' source, then the X object's members (moe: a
        route object's, ``decode.route``)."""
        if not self.moe:
            return "", ()
        types = moe_k.types(p, experts=self.experts, top=self.top, slots=self.slots, units=self.units, bias=self.bias,
                            xpay=XPAY, gating=self.gating)
        return types + "\n", (f"{p}_rp route",)

    def _moe_vars(self, p: str, consts: dict[str, int]) -> dict[str, object]:
        """(moe) The template variables of the MoE paths: the routing's source (``decode.route``; its types:
        ``_x_payloads``), the side chunk, the plan's layout."""
        if not self.moe:
            return {}
        S, nc = self.slots, self.chains
        iw = moe_k.item_words(S)
        subs, meta, _ = moe_k.plan_layout(self.units, nc, self.parts)
        assert nc == 1 or iw * moe_k.max_items(nc) <= 96 and META + 96 + 2 * META <= subs
        route = moe_k.render(p, consts | {"META": META, "SLOTS": S, "ITEM_WORDS": iw},
                             experts=self.experts, top=self.top, cols=COLS,
                             a_packet=AID if self.a_bcast else None, gating=self.gating, shared_gate=self.shared_gate,
                             units=self.units, shared_exp=bool(self.hc), a_chain=self.a_chain,
                             bias=self.bias, scale=self.scale)
        # (the items' first word in an expert object and its plan, the templates' after its metadata, two chains: after
        # the items)
        item_at, tpl_at = items_at(nc), META if nc == 1 else META + 96
        return {"route": route, "SIDE": self.max_g - 1, "PLAN_SUBS": subs, "ITEM_AT": item_at, "TPL_AT": tpl_at,
                "PLAN_META": meta, "ITEM_WORDS": iw, "route_page": self.helper_page("ROUTE")}

    @property
    def a_chain(self) -> int:
        """(moe) The columns of a chain whose model cores take its first column's A stream (``decode.route.render``: the
        expert object's M_NTH); 1: every core takes its own column's."""
        return 1

    @property
    def d_cols(self) -> list[int]:
        """The columns whose model cores drain a D stream."""
        return []

    def _extra_workers(self, s: _Streams) -> tuple[list[Worker], list[tuple[int, ObjectFifo]]]:
        """The model cores' workers and their D streams (column, ObjectFifo, in ``d_cols`` order), on the shared
        streams ``s`` (their locks: ``_locks``)."""
        return [], []

    def _acc_type(self) -> MemType:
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

    def get_design(self) -> Module:
        p, P = self.pfx, self.PREFIX
        bf, u8, i32, f32 = bfloat16, np.uint8, np.int32, np.float32
        a_ty = array((self.tile_bytes,), u8)
        x_ty = array((XB // 2,), bf)
        c_ty = array((C_LEN,), bf)
        rr_ty = array((self.R_LEN,), bf)  # (an R object)
        cmd_ty = array((CMD_WORDS,), i32)
        # (16 slots: the answers' 1 / rms alone; the helper's partial rows in its accumulators, hacc)
        r_ty = array((8 * self.slots if self.slots == 16 else self.yn,), f32)
        hacc_ty = array((2 * self.yn,), f32)
        W = self.workspace()
        ws_ty = array((W["size"] // 4,), i32)
        xp_ty = array((self.xp_bytes,), u8)
        xs_ty = array((self.xs_bytes,), u8)
        hs_ty = array((self.hs_bytes,), u8)
        # (the helper's squares; a states design's coefficient sets after them, [set 8][state 8][slot 4]: ``hcoef``)
        sq_ty = array((8 * self.slots + (256 if self.states else 0),), f32)
        hres_ty = array((max(self.hres_bytes, 4) // 4,), f32)  # (8 slots: slots 4 .. 7's residual)
        oh_ty = array((ONEHOT.size,), np.int8)  # (8 slots: the B operands of the helper's 16-k sums)
        s8 = self.slots >= 8  # (16 slots: the 8-slot machinery per lane)
        s16 = self.slots == 16
        win_ty = array((2 * WIN_FLOATS,), f32)  # (16 slots: two windows)
        hst_ty = array((4,), i32)  # (help_flag: the helper's count of model work)
        # (states: the column's states, the banks, a blend's f / gn and its g (then its output), ``hink``, ``hblend``)
        ist_ty = array(((INK_STATES + 2 * INK_BANKS + 3) * SLOTS * self.h8,), f32)

        def kernel(name: str, *args: type) -> Kernel:
            return Kernel(f"{p}_{name}", list(args))

        # the main core's kernels by the names ``_main_core`` takes them (moe: the sub-phases', before its acc buffer)
        km_moe: dict[str, Kernel]
        km_moe = {"sub": kernel("sub", ws_ty, cmd_ty), "lstrip": kernel("lstrip", ws_ty, cmd_ty)} if self.moe else {}
        if self.moe and s8:  # (a down tile's acc of slots 4 .. 7 on the helper, F_EMITA's rounds of them)
            assert self.ACC8_AT, "an MoE design of 8 slots: the model's ACC8_AT"
            km_moe |= {"hacc8c": kernel("hacc8c", ws_ty, cmd_ty), "acc4": kernel("acc4", ws_ty, self._acc_type())}
        km_moe |= {"qgu": kernel("qgu", ws_ty, cmd_ty)} if self.moe and self.qtails else {}
        km: dict[str, Kernel]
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
        akw, amt = ({"packet": AID}, {"channel": A_MT}) if self.a_bcast else ({}, {})
        a_l3 = [ObjectFifo(a_ty, name=f"{P}_A{c}", depth=self.A_DEPTH, **akw) for c in range(COLS)]
        a_l1 = [a_l3[c].cons(depth=self.A_DEPTH, **amt).forward(tile=Tile(c, 1), depth=self.A_FWD, name=f"{P}_a{c}")
                for c in range(COLS)]
        # (moe: the X stream packet-switched, its channel also carries the control packets into the shim's TileControl)
        x_l3 = [ObjectFifo(x_ty, name=f"{P}_X{c}", depth=self.X_DEPTH,
                           **({"packet": XID} if self.moe or self.bcast else {})) for c in range(COLS)]
        if self.bcast:  # (past the memtile too: the broadcast shares the cores' channels)
            x_l1 = [ObjectFifo(x_ty, name=f"{P}_x{c}", depth=1, packet=XC_ID) for c in range(COLS)]
            for c in range(COLS):
                ObjectFifoLink(x_l3[c].cons(depth=self.X_DEPTH), x_l1[c].prod(), Tile(c, 1))
        else:
            x_l1 = [x_l3[c].cons(depth=self.X_DEPTH).forward(tile=Tile(c, 1), depth=1, name=f"{P}_x{c}")
                    for c in range(COLS)]
        x_kw = {"channel": X_CH} if self.bcast else {}  # (a consumer's X channel: the broadcast's route names it)
        c_fifos = [ObjectFifo(c_ty, name=f"{P}_C{c}", depth=2) for c in range(COLS)]
        cmds = [ObjectFifo(cmd_ty, name=f"{P}_cmd{c}", depth=2) for c in range(COLS)]
        m_fifos = [ObjectFifo(c_ty, name=f"{P}_M{c}", depth=2) for c in range(COLS)] if self.msg else []
        r_fifos = [ObjectFifo(rr_ty, name=f"{P}_R{c}", depth=2) for c in range(COLS)] if self.relay else []
        # (16 slots: one buffer, the helper's partial rows of a row tile's chunks accumulated in it)
        ress = [ObjectFifo(r_ty, name=f"{P}_res{c}", depth=1 if self.tight else 2) for c in range(COLS)]

        workers = []
        self._locks: list[Lock] = []  # (the model's: ``_extra_workers``)
        self._flows: list[Flow | PacketFlow] = []  # (the model's packet flows: ``_extra_workers``)
        self._dmas: list[TileDma] = []  # (16 slots: the row windows' BD chains, ``_windows``)
        # (16 slots: per column the memtile, the window streams, the rows buffer)
        self._win_probe: list[tuple[Tile, Flow, Flow, list[Buffer]]] = []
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
            main: dict[str, object]
            main = {"a_f": a_l1[c].cons(depth=3 if s16 else self.A_L1),
                    "x_f": x_l1[c].cons(depth=self.x_l1_depth, **x_kw), "c_f": c_fifos[c].prod(), "cmd_f": cmds[c].prod(),
                    "res_f": ress[c].cons()}
            main |= {"m_f": m_fifos[c].prod()} if self.msg else {}
            main |= {"r_f": r_fifos[c].cons()} if self.relay else {}
            main |= km_moe | ({"acc": self._acc(c)} if self.moe else {}) | ({"hres": hres[0]} if s8 else {})
            main |= dict(zip(("win_out", "win_in", "hacc"), wins)) | km
            main |= {"ws": ws, "xp": xp, "xs": xs, "col": (COLS if self.paged else 0) + c}
            main |= {f"placed{i}": b for i, b in enumerate([*pg_main.get(c, []), *grids.get((c, 0), []), *self._act_tab(c)])}
            workers.append(named_worker(self._main_core, main, tile=Tile(c, mr), stack_size=self.stacks[0],
                                        while_true=False))
            help_args: dict[str, Buffer | Kernel] = {}
            if self.help_flag:
                hk, hb = self._help(c)
                help_args = {"hst": Buffer(hst_ty, name=f"{P}_hst{c}", tile=Tile(c, hr), initial_value=np.zeros(4, np.int32)),
                             "hk": hk, "hb": hb}
            helper: dict[str, object]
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
            plan = [Buffer(array((self.plan_bytes // 4,), np.int32), name=f"{P}_plan{c}", tile=Tile(c, hr),
                           address=self.l1_8()["h_plan"])] if self.plan_h else []
            helper |= {f"placed{i}": b for i, b in enumerate([*pg_help.get(c, []), *grids.get((c, 1), []), *plan,
                                                               *self._sig_tab(c)])}
            workers.append(named_worker(self._helper_core, helper, tile=Tile(c, hr), stack_size=self.stacks[1],
                                        while_true=False))
        s = _Streams(p=p, a_ty=a_ty, x_ty=x_ty, c_ty=c_ty, r_ty=rr_ty, a_l1=a_l1, x_l1=x_l1, m_fifos=m_fifos, r_fifos=r_fifos,
                     ws=m_ws, xs=m_xs, xp=xps, sq=sqs, x_kw=x_kw)
        extra, d_fifos = self._extra_workers(s)
        workers += extra
        a_prod = [f.prod(tile=Tile(c, 0), channel=self.ENDPOINTS["A"][1]) for c, f in enumerate(a_l3)]
        x_prod = [f.prod(tile=Tile(c, 0), channel=self.ENDPOINTS["X"][1]) for c, f in enumerate(x_l3)]
        c_cons = [f.cons(tile=Tile(c, 0), channel=self.ENDPOINTS["C"][1]) for c, f in enumerate(c_fifos)]
        d_cons = [f.cons(tile=Tile(c, 0), channel=self.ENDPOINTS["D"][1]) for c, f in d_fifos]
        d_len = [f.obj_type.nbytes // 2 for _, f in d_fifos]  # (whole objects)
        a_n, x_n, c_n = COLS * self.tile_bytes // 2, COLS * XB // 2, COLS * C_LEN + sum(d_len)

        def seq(W_: RuntimeData, ACT: RuntimeData, OUT: RuntimeData, a_h: list[ObjectFifoHandle],
                x_h: list[ObjectFifoHandle], c_h: list[ObjectFifoHandle],
                d_h: list[ObjectFifoHandle]) -> None:  # the probe: one task per stream, in ENDPOINTS order
            for c in range(COLS):
                a_h[c].fill(W_, linear_tap(a_n, c * self.tile_bytes // 2, self.tile_bytes // 2))
            for c in range(COLS):
                x_h[c].fill(ACT, linear_tap(x_n, c * XB // 2, XB // 2))
            for c in range(COLS):
                c_h[c].drain(OUT, linear_tap(c_n, c * C_LEN, C_LEN), wait=True)
            for c in range(len(d_h)):
                d_h[c].drain(OUT, linear_tap(c_n, COLS * C_LEN + sum(d_len[:c]), d_len[c]), wait=True)
            # (the rows buffers' streams, which the host's tasks run: awaited tasks make ``array.lower`` route the
            # memtiles' task-complete tokens, which ``Sequence.mem_task`` waits for)
            wins = [f.endpoint(mem).task(Bd(b, tap=TAP((WIN_FLOATS,), 0, [WIN_FLOATS], [1])), wait=True)
                    for mem, f_out, f_in, bufs in self._win_probe for f in (f_out, f_in) for b in bufs]
            for t in wins:
                t.start()
            for t in wins:
                t.await_()

        rt = Runtime(seq, [array((a_n,), bf), array((x_n,), bf), array((c_n,), bf),
                           a_prod, x_prod, c_cons, d_cons])
        for f in pg_flows + self._flows:
            rt.add_flow(f)
        for lk in pg_locks + self._locks:
            rt.add_lock(lk)
        for d in self._dmas:
            rt.add_tile_dma(d)
        module = Program(rt, workers=workers, shared_receivers=self.shared_receivers,
                         compact=self.compact).resolve_program()
        self._place(module, W["size"])
        return module

    def _grids(self) -> dict[tuple[int, int], list[Buffer]]:
        """(``tables``) The gather tables: per core ((column, 0) the main core, (column, 1) the helper) two copies at
        TAB, used through their addresses only; a resident format's in them, else every table comes with its format's
        page."""
        if not self.tables:
            return {}
        P = self.PREFIX
        t_ty = array((TAB_BYTES // 4,), np.uint32)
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
        return [Buffer(array((words.size,), np.uint32), name=f"{self.PREFIX}_hsig{c}_{i}",
                       tile=Tile(c, self.HELPER_ROW), address=a - 0x70000, initial_value=words)
                for i, a in enumerate(self.sig8_addresses())]

    def _act_tab(self, c: int) -> list[Buffer]:
        """(8 slots) Column c's helper's copies of the activation's table, read through their addresses."""
        if self.slots < 8:
            return []
        words = kmath.TABLES[self.act].table_words()
        at = [self.l1_8()["h_act"]] if self.tight else list(self._act8_at())
        return [Buffer(array((words.size,), np.uint32), name=f"{self.PREFIX}_mact{c}_{i}",
                       tile=Tile(c, self.HELPER_ROW), address=a, initial_value=words) for i, a in enumerate(at)]

    def _place(self, module: Module, ws_bytes: int) -> None:
        """On the resolved design: the A FIFOs' memtile pools (``a_walk``), the L1 addresses of the cores' buffers and
        objects (8 slots: ``l1_8``; ``pin``: ``TAB_PIN``; the model cores': ``_pins``), the broadcasts' packet flows."""
        P, s8 = self.PREFIX, self.slots >= 8
        if self.a_walk:  # (the A FIFOs' memtile pools: one buffer a BD a side walks, ``a_depth``)
            walk_pools(module, {f"{P}_A{c}" for c in range(COLS)})
        at = self._pins()
        pools: dict[str, list[int]] = {}
        if self.tight:  # (``l1_8``)
            L = self.l1_8()
            for c in range(COLS):
                at |= {f"{P}_ws{c}": L["m_ws"], f"{P}_xs{c}": L["m_xs"], f"{P}_xp{c}": L["h_xp"], f"{P}_hres{c}": L["h_hres"],
                       f"{P}_hst{c}": L["h_hst"]}
                pools[f"{P}_res{c}"] = [L["h_res"]]
        elif self.pin:  # (the workspace after the place of a table's copy at region 2's start, the sum panels after it:
            # ``TAB_PIN``; ``array.alloc`` places the main core's A objects in what they leave free, regions 0 and 1
            # after its stack)
            a0, a1 = self.stacks[0], 0x4000
            ws_at = TAB_PIN[0][0] - 0x70000 + TAB_BYTES
            assert a0 + self.tile_bytes <= a1 and a1 + self.tile_bytes <= ws_at - TAB_BYTES, (a0, a1, ws_at)
            assert ws_at + ws_bytes + self.xs_bytes <= TAB_PIN[0][1] - 0x70000, (ws_at, ws_bytes, self.xs_bytes)
            for c in range(COLS):
                at |= {f"{P}_ws{c}": ws_at, f"{P}_xs{c}": ws_at + ws_bytes}
        elif s8:  # (the workspace and the sum panels in the main core's regions 1, 2: the A buffers in regions 0, 3)
            at |= {f"{P}_ws{c}": WS8_AT for c in range(COLS)} | {f"{P}_xs{c}": WS8_AT + ws_bytes for c in range(COLS)}
            assert WS8_AT + ws_bytes + self.xs_bytes + self.tile_bytes + XB + 4 * 2 * C_LEN <= 0x10000
        if at or pools:
            pin_l1_buffers(module, fifo=lambda name, depth: pools.get(name), buffer=at.get)
        if self.bcast:
            packet_flow(module, BC_ID, (BC_COL, 0), self.ENDPOINTS["X"][1],
                        [(c, r, X_CH) for c in range(COLS) for r in (self.MAIN_ROW, *self._x_rows())])
        for i, (c, d) in enumerate(self.a_bcast):
            packet_flow(module, AB_ID + i, (c, 0), self.ENDPOINTS["A"][1], [(c, 1, A_MT), (d, 1, A_MT)])

    WIN_BDS: ClassVar[dict[int, range]] = {WIN_MT_IN: range(16, 19), WIN_MT_OUT: range(40, 43)}  # (the memtile
    # BDs the static channels leave the window streams: an even channel's 10 .. 20, an odd one's 34 .. 44)

    def win_tasks(self, seq: Sequence, col: int, region: Region, meta: np.ndarray) -> None:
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

    def loadr_task(self, seq: Sequence, col: int) -> None:
        """(16 slots) The memtile task that writes the residual from the main core's F_LOADR objects (``model.ModelOverlay._write_loadr``)
        into ``res_at``, after the last writer of the previous step's (ML_RES)."""
        res = (txn.mem_lock(ML_RES), 1)
        seq.mem_task(col, txn.S2MM, WIN_MT_IN, self.WIN_BDS[WIN_MT_IN],
                     txn.mem_bd_words(addr=self.res_at, nwords=16 * self.h8, acquire=(*res, True), release=res))

    def _windows(self, c: int, win_ty: MemType) -> list[Buffer]:
        """(16 slots) Column c's row windows (module docstring "Row windows (16 slots)"): the main core's two window-out buffers and
        the helper's two window-in buffers with their locks and BD chains, the memtile's rows buffer, the two flows (the
        memtile's tasks: the host's, ``win_tasks``). Returns the buffers the main core's ``collect`` takes."""
        P, f32 = self.PREFIX, np.float32
        main, helper, mem = Tile(c, self.MAIN_ROW), Tile(c, self.HELPER_ROW), Tile(c, 1)
        wo, wi = Buffer(win_ty, tile=main, name=f"{P}_wo{c}"), Buffer(win_ty, tile=helper, name=f"{P}_wi{c}")
        oe, of_ = Lock(main, lock_id=L_WE, init=2, name=f"{P}_woe{c}"), Lock(main, lock_id=L_WF, init=0, name=f"{P}_wof{c}")
        ie, if_ = Lock(helper, lock_id=L_WE, init=2, name=f"{P}_wie{c}"), Lock(helper, lock_id=L_WF, init=0, name=f"{P}_wif{c}")
        f_out = Flow(main, mem, src_channel=1, dst_channel=WIN_MT_IN, name=f"{P}_wout{c}")
        f_in = Flow(mem, helper, src_channel=WIN_MT_OUT, dst_channel=0, name=f"{P}_win{c}")
        # (the memtile's buffers: the rows, the residual; the probe's tasks on the streams keep them, the host's BDs
        # alone do not)
        bufs = [Buffer(array((self.res_bytes // 4,), f32), tile=mem, name=f"{P}_mres{c}", address=self.res_at)]
        if self.rows_bytes:
            bufs.append(Buffer(array((self.rows_bytes // 4,), f32), tile=mem, name=f"{P}_rows{c}", address=ROWS_AT))
        self._win_probe.append((mem, f_out, f_in, bufs))
        self._flows += [f_out, f_in]
        self._locks += [oe, of_, ie, if_, Lock(mem, lock_id=ML_DONE, init=0, name=f"{P}_wml{c}"),
                        Lock(mem, lock_id=ML_RES, init=1, name=f"{P}_wmr{c}")]

        def part(i: int) -> TAP:
            return TAP((2 * WIN_FLOATS,), i * WIN_FLOATS, [WIN_FLOATS], [1])
        self._dmas += [TileDma(main, [DmaChannel(MM2S, f_out.endpoint(main),
                                                 [Bd(wo, tap=part(i), acquire=of_, release=oe)
                                                  for i in range(2)])]),
                       TileDma(helper, [DmaChannel(S2MM, f_in.endpoint(helper),
                                                   [Bd(wi, tap=part(i), acquire=ie, release=if_)
                                                    for i in range(2)])])]
        return [wo, wi]

    def check_endpoints(self, insts: np.ndarray) -> None:
        """Assert that the builder gave every stream the shim channel ``ENDPOINTS`` names (the probe's queue pushes) and
        the memtiles' task-complete tokens ``txn.MEM_CONTROLLER_ID`` (16 slots: ``Sequence.mem_task`` waits for
        them)."""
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
    a_ty: MemType
    x_ty: MemType
    c_ty: MemType
    r_ty: MemType  # an R object
    a_l1: list[ObjectFifo]  # per column the A stream's L1 ObjectFifo (broadcast: a model core may consume it)
    x_l1: list[ObjectFifo]
    m_fifos: list[ObjectFifo]  # the main cores' M streams (msg)
    r_fifos: list[ObjectFifo]  # the R streams to the main cores (relay)
    ws: list[Buffer]  # per column the main core's workspace and sum panels (``workspace``, xs: a model core may use the
    xs: list[Buffer]  # regions idle while its objects run; LENDS_WS)
    xp: list[Buffer]  # per column the helper's x panels (a model core may use them while its objects run)
    sq: list[Buffer]  # per column the input's sums of squares of a normed phase, the helper's (8 slots: in the HS8_ROW
    # core's memory)
    x_kw: dict[str, int]  # the arguments of a consumer's handle of x_l1

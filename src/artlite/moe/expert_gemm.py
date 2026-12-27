"""The experts' GEMMs of an MoE layer's prefill: per column a work list of chunks, each ``CHUNK`` = 3 x 64 tokens of
one expert (``ExpertGemmOperator``, a GemmQd per column: the dequantizing core at row 2, MAC cores at rows 3 .. 5).

Column c runs n_c chunks (scratchpad parameter ``N_PARAM`` c, read by its cores). Chunk k reads its A rows from the
column's k-th slot of the A argument (``kind`` "gu": the gathered inputs' bfp16 panels, hidden wide; "down": the gate /
up GEMM's H panels) and writes the k-th slot of C, and streams the weights of its expert, whose slab addresses the
column's control blocks hold (``ctl``: the host writes them per layer, ``plan``). Most chunks hold fewer valid rows than
CHUNK (an expert's pairs: a median of ~20 at 2048 tokens), so the rows that move are a chunk's 64-row strips with valid
rows: MAC row 0's always, rows 1 and 2's together when the chunk has more than 64 (``active``; the column's last chunk
always: its drains carry the tokens the sequence waits for). The control stream's block k (``bodies``):

- the weights: the column's MM2S1 is packet-switched (``ctl.XID`` to the memtile; ``ctl.CID`` to the shim's
  TileControl); block k pushes chunk k's weight tasks (``w_chains``, at the expert's slab: "gu" a task per expert half,
  "down" one task of both halves' tiles: the halves are the K chunks of its row-group tiles), then block k + 1. A pair
  of chunks of one expert (``plan``: the first of an even column and of the next one) reads them once: the even
  column's go to both memtiles (``ctl.PAIR``), the odd column's blocks hold no weight tasks (with chunks of thousands
  of pairs the weights are most of what the GEMMs read);
- A: per chunk a task of 3 BDs on MM2S0 (``a_bds``), a strip each, run once per piece of the strips (``a_pieces``). The
  column's memtile holds one chunk's strips, resident for its passes, each resent per pass and slot to its row, as a
  ring (``l1_layout.ring_pools``): the memory of a strip's piece is free after its last pass, and its first pass waits
  for that piece alone. A chunk's task is queued a chunk early (block k has chunk k + 1's: ``ahead``; a pair's odd
  column gets each block a chunk early), so the strips come in behind the last pass of the chunk before instead of while
  the MAC cores wait (MiniCPM5's gate / up: 31 us of a 200 us chunk, twice that when every column loads). An inactive
  strip's piece is one marker panel (``MARKER``: all ones, the column's control buffer's last words), which the
  memtile's S2MM, in finish-on-TLAST mode, takes as the whole piece; a MAC core that finds the marker in its strip's
  first panel (``chk``) writes no C;
- the bands: the rows of a strip come in bands of 16, those with tokens first (``plan.strip_rows``), and the first panel
  of the next band is a marker: the MAC cores multiply, activate and pack the bands before it alone (a C tile in halves,
  ``csplit``: the MMULs of one half or, from the third band on, of both; a chunk of up to three takes as long as its D
  objects: Inkling's NVFP4 experts 9.8 instead of 11.5 ms a layer with 64 tokens, 14.3 of 15.9 with 1024, 28.6 of 30.0
  with 4096). In the gathered inputs the host writes the markers (``marks``), in H the gate / up's cores, for the down;
- D: the dequantized k-tiles, two objects on the dequantizing core and on each MAC core; a situ gate / up's MAC cores
  hold three (``d_mac``), so that the dequantizing core goes on while a pass's epilogue runs;
- C: a gate / up's as bfp16 panels, a down's as rows of bf16 or (``y_bfp16``) of bfp16ebs8 blocks of 8 values, 9 bytes a
  block, packed from the MAC tiles: the combine reads them on the DDR, its bound, in 9 / 16 of the bytes (a rounding more
  per value of an expert's output);
- C's objects: row 0's straight to the shim's S2MM0, rows 1 and 2's joined in the memtile to S2MM1; per chunk a drain
  task on each channel that has objects (``drain_taps``: a BD iterating over the chunk's C objects, BD set k % 2; block
  k + 2 waits for chunk k's drains by a shim lock, ``LOCKS``, which their BDs release once per object; an odd column's
  first block with weights of its own waits for all the chunks before it, whose weights came from the other column's
  channel), the last chunk's with a token. The down's Y is in mini-blocks of ``Y_BLOCK`` tokens (``y_layout``): per
  mini-block its tokens' rows of each C object in turn (per token a C object holds ``vp`` runs of the pass's outputs),
  so the runs of a token's row, which the combine gathers (16 to 26), lie ``Y_BLOCK`` rows apart: on 5 to 10 pages of
  4 KB (Windows' NPU mappings), where a chunk's rows between them would put each on a page of its own.

The pairs of columns start one after the other (``stagger``), so that they do not all load their strips at once.

"gu": the halves' gate / up rows of the slab ("exp_gu": per half its groups of 64 gate and 64 up rows in
``formats.gu_tiles`` tiles x 2 K chunks, ``decode.image.gate_up_rows``), passes of ``GU_ROWS`` rows (64 outputs; a
planar format's: one SiLU group, in two halves; half a group, 64 rows, where its passes cannot hold one:
``gemm.geometry.gu_groups``) in the halves' order: H = silu(gate) up as bfp16 panels of the expert's
width. "down": the slab's "exp_down" (all hidden rows over a half's columns, row groups of 4), the halves as two K
chunks one slab stride apart (A: the expert's H, 512 columns), two slots per C object (``GemmQOperator.slots``), passes
of up to 4 tiles of at most 64 rows (21-row tiles 3: 9 passes instead of 13 of 2, 195 -> 168 us per chunk). Tile
formats: Q4_K, Q4_1_64 and BFP16 (tile-major; a header expanded per super-block, or the halves' headers straight into
their scale workspaces), the planar ones (Q6_K, Q5_K, Q3_K, IQ3_XXS's units: ``formats.Slot.unit_bytes``).

An expert of other parts (``expert_halves``, a part's bytes ``half_bytes`` apart, the experts ``stride``; Inkling's
units of 512, 512 and 128 channels): a gate / up over a ``decode.image.Region.qt`` input (the hidden 2304:
per group of 4 row tiles their 2 full chunks each, then the group's tail tile) in passes of one group (its whole
[8 gate | 8 up] windows: 64 rows, Q8_0's 32, Q5_K's 48 of 52; a weight task of 3 BDs, a K chunk's units over the group's
tiles, the tail tile's units, one a row tile; a format with a header unit: the tail tile's, then its super-blocks, whose
records ``DqKernels.qt`` moves to super-block 0's rows), C = situ(gate, up)
(``act``), its outputs from column ``col0`` of a wider H. An item's passes may continue in the next part's weights
(``streams``' ``parts``: units in equal items of one design, whatever their channels; the later part's tasks are a block
of their own, which runs once the first's have left the shim, in the same BDs). Its down is one operator: units 0 and 1
as the two halves, 2 super-blocks a slot (G 2, per slot and half a BD), and in every slot after them 2 k-tiles of
unit 2 (``third``: tiles of row groups of half a super-block, G 8: slot j's are the k-tiles 2 j, 2 j + 1 of 4; the tile,
one weight object, comes whole in every slot, a BD). Its 6 weight BDs leave none to queue A strips
early. A chunk's drained objects count on its shim lock, at most ``MAX_REPEAT`` (Q8_0's units: 3 items, not 2).
"""

import functools
from dataclasses import replace

import numpy as np
from aie.dialects import arith
from aie.dialects._aiex_ops_gen import npu_sync as _npu_sync
from aie.dialects.aie import T
from aie.dialects.aiex import _as_i32, npu_maskwrite32, npu_write32
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    Packet,
    Port,
    Program,
    Runtime,
    ScratchpadParameter,
    TaskGroup,
    Transport,
    Worker,
    sync_parameters,
)
from aie.iron.controlflow import if_, range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from .. import _native, txn
from ..formats import FORMATS, KT, gu_tiles, slot
from ..formats.common import table_copies
from ..gemm.dataflow import Dataflow
from ..gemm.gemm_qd import D_DEPTH, GemmQdOperator
from ..gemm.geometry import Geometry, L1Plan, gu_groups, pack_plan, planar
from ..npu_regs import EVENT_LOCK_STALL, EVENT_MEMORY_STALL, window_counter_writes
from ..operators import bfp16, templating
from ..operators.base import ArgSpec
from ..operators.design import COLS, packet_flow, range32, stream_walk
from ..operators.l1_layout import pin_l1_buffers, ring_pools
from . import ctl
from .plan import CHUNK, STRIP, Plan

MAC_ROWS, M = 3, STRIP
assert CHUNK == MAC_ROWS * M, "a chunk's tokens"
# tokens of a mini-block of the down's Y (``ExpertGemmOperator.y_layout``). A smaller one puts a token's row on fewer
# pages for the combine and cuts the down's writes into shorter runs; 16 and more cost the combine on 4 KB pages
Y_BLOCK = 8
assert M % Y_BLOCK == 0, "a MAC row's tokens in whole mini-blocks"
N_PARAM = "eg_n"  # (+ the column: its chunks; bits 8 .. 19 its gathered row groups, from bit 20 PARO's slot items)
N_GROUPS, N_ITEMS = 8, 20  # (the fields' first bits)
BLOCK_BDS = (14, 15)  # the control blocks' shim BDs (the sequence's own, block 0's fill: 0)
W_BDS = (8, 9, 10, 11, 12, 13)  # the weight tasks' BDs (a down of two header units: 6, Q2_K's)
A_BDS = (1, 2, 3)  # a chunk's A strips (MM2S0; the second set: ``ExpertGemmOperator.a_bds``)
C_BDS = ((4, 5), (6, 7))  # per BD set (chunk parity): row 0's drain (S2MM0), rows 1 and 2's (S2MM1)
LOCKS = (2, 3)  # the drain sets' shim locks
A_CH, B_CH = 0, 1  # the memtile's S2MM channels of the A object (finish-on-TLAST) and of the weights
MEM_S2MM_CTRL = 0xA0600  # + 8 channel: a memtile's DMA_S2MM_<ch>_Ctrl (AM029; FoT_Mode bits 17:16, 1: no counts)
MARKER = 32  # words of a column's control buffer at its end, all ones (a panel of them: an inactive strip)
MEMTILE_BYTES = 512 * 1024
MAX_REPEAT = 63  # (a memtile object's repeats: its lock's range)


_CHK = templating.load("artlite/moe/expert_gemm.cc.jinja")


class ExpertGemmOperator(GemmQdOperator):
    """Per column n_c chunks of CHUNK tokens of an expert (module docstring): ``kind`` "gu" / "down", the slab block's
    tile format ``fmt`` of R rows, ``row_tiles`` per expert half (G: its row groups), K the inputs (gu: the hidden
    size), tiles of tile_bytes over kc columns (gu: K chunks in groups of kc_group); ``cap``: chunks per column at most
    (the A and C arguments' slots); ``out``: C's columns per token (gu: the expert's width; down: the hidden size; C's
    rows ``N`` wide: whole passes, Q6_K's 47 tiles of 44 rows as 12 passes of 4: 2112, the last tile's rows the next
    half's bytes, never read). ``of``: from a layer's slab region."""

    # The columns' chunks take the same time, so columns that start together load each chunk's A (442 KB of MiniCPM5's gate /
    # up: 31 us of its shim channel) at the same time, more than the DDR gives; a quarter of a chunk between the pairs'
    # starts (a pair's columns take their weights together) spreads the loads: MiniCPM5's gate / up at 4096 tokens 12.1 ->
    # 10.9 ms a layer (+-15 us alike), its Q4_K down 6.9 -> 6.7. The last pair starts three quarters late: from this many
    # chunks with all rows active in a column on (its 1024-token chunks: 16; at 512, 9, the waits cost what they save).
    STAGGER_FROM = 12
    GU_ROWS = 128  # rows of a gate / up pass (128: its A strip resent half as often as at 64)
    # ablate "ev_dq" / "ev_mm" / "ev_kt" (GemmQOperator's event0 / 1 windows): the sequence programs the cores'
    # performance counters (``npu_regs.window_counter_writes``; values at ``CORE.address(k)``): 0: cycles in the
    # windows, 1: lock stall cycles ("memstall": memory stall), 2: all cycles, 3: windows; "mc_<event>" (one or two): the
    # memory modules' counters (``MEM.address(0 / 1)``) count those events (pulses) or their cycles (levels)
    mac_stack = 2048  # (the MAC cores' stack)
    bands = True
    # (an odd column's memtile takes its weights from two flows, its own column's and a pair's: in turn, ``streams``)
    AIECC_FLAGS = ("--allow-deadlock-prone-routing",)

    def __init__(self, *, kind: str, fmt: str, R: int, row_tiles: int, G: int, K: int, tile_bytes: int, kc: int,
                 kc_group: int, cap: int, out: int, expert_halves: int = 2, qt: int = 0, act: str = "silu",
                 situ_lb: float = 25.0, a_pitch: int = 0, third: int = 0, ablate: tuple[str, ...] = (),
                 y_bfp16: bool = False):
        """expert_halves: the expert's parts this operator streams (1, 2); qt: a gate / up's ``Region.qt`` tail
        (super-blocks); act: the gate / up's activation ("silu", "situ" of linear beta ``situ_lb``); a_pitch: (down) the
        columns of a token's A (its gate / up's H, of whole passes: ``out`` of that operator; default its K); third: (down)
        the columns of the expert's third part, after the halves' (module docstring); y_bfp16: (down) its rows of Y as
        bfp16ebs8 blocks of 8 values (``y_layout``)."""
        assert kind in ("gu", "down") and expert_halves in (1, 2) and (not qt or (kind == "gu" and expert_halves == 1))
        assert not (a_pitch or third or y_bfp16) or kind == "down"
        self.c_blocks = y_bfp16
        self.kind, self.cap, self.eh, self.a_pitch, self.third = kind, cap, expert_halves, a_pitch, third
        # (the MAC cores' D objects; the dequantizing core's: ``D_DEPTH``)
        self.d_mac = D_DEPTH + (kind == "gu" and act == "situ")
        self._blocks: dict[tuple, _native.CtlBlocks] = {}
        eh = expert_halves
        kw: dict[str, object]
        if kind == "gu":
            if qt:  # (passes of one tail group's row tiles: their whole [8 gate | 8 up] windows, 64 rows, Q8_0's 8-row
                # tiles 32, Q5_K's 13-row ones 48)
                tp = kc // 256 // qt
                rows = tp * R // 16 * 16
                assert planar(fmt, R, kc) and rows in (32, 48, 64), (fmt, R)
            elif gu_groups(fmt, R, kc):  # (a whole SiLU group)
                tp, rows = gu_tiles(R), self.GU_ROWS
            elif planar(fmt, R, kc):  # (half a group: Q8_0's 8 tiles of 8 rows)
                tp, rows = 64 // R, 64
            else:  # (64 rows where two weight objects of 128 do not fit beside the A strips: BFP16's at a K of 2048)
                rows, slice_bytes = self.GU_ROWS, FORMATS[fmt].slice_bytes(R)
                if (MAC_ROWS * M * K + (MAC_ROWS - 1) * M * rows // 2) * 9 // 8 + 2 * rows // R * slice_bytes > MEMTILE_BYTES:
                    rows = 64
                tp = rows // R
            assert row_tiles % tp == 0, (fmt, R, row_tiles)
            ph = row_tiles // tp  # passes per half
            kw = {"fmt": fmt, "rows": R, "K": K, "N": out, "passes": eh * ph,
                  "out_cols": [[rows // 2 * p for p in range(eh * ph)]] * COLS, "kc_group": kc_group,
                  "region_rt": row_tiles, "silu": True, "act": act, "c_bfp16": True,
                  "blocks": ((0, eh * ph),), "tiles": tp, "pingpong": rows == 64, "situ_lb": situ_lb}
            if qt:
                kw["qt"] = ((0, 0, row_tiles),)
            self.ph = ph
        else:
            assert eh == 2, "a down of both halves"
            tiles = min(4, 64 // R)  # (the C packing's MAC columns: at most 64; Q3_K's 21 rows 3, IQ3_XXS's 23 2)
            if -(-row_tiles // tiles) * G > MAX_REPEAT:  # (whole passes of at most 63 A strips, the lock's range: up to 64
                # MAC columns, Q8_0's 8 tiles of 8 rows)
                tiles = max(t for t in range(1, 64 // R + 1) if row_tiles % t == 0 and row_tiles // t * G <= MAX_REPEAT)
            passes = -(-row_tiles // tiles)
            assert passes * G <= MAX_REPEAT, (passes, G)
            row = -(-2 * tiles * R // 8) * 8  # (a C object's token row: two slots' rows, whole 8-value items)
            kw = {"fmt": fmt, "rows": R, "K": 2 * kc, "N": max(out, passes * G // 2 * row), "passes": passes,
                  "out_cols": [[tiles * G * R * p for p in range(passes)]] * COLS, "kc_group": 1,
                  "region_rt": row_tiles, "rt_stride": 1, "groups": G,
                  "blocks": ((0, passes),), "c_pack": True, "slots": 2}
            if planar(fmt, R, kc):
                kw["tiles"] = tiles
            self.ph = passes
        if ablate:  # (GemmQOperator's experiment switches)
            kw["ablate"] = ablate
        super().__init__(mac_rows=MAC_ROWS, m=M, M=CHUNK, tile_bytes=tile_bytes, col_bytes=0, kc=kc, **kw)
        if third:  # (in every slot its k-tiles after the halves')
            assert not self.hdr_units and self.slots == G and third == kc // (2 * self.nsb), (fmt, R, third)
            assert self.tiles % self.nsb == 0 and row_tiles % self.tiles == 0, (R, row_tiles)
            self.geo = replace(self.geo, KA=self.geo.KA + third)
            self.flow = Dataflow.make(self.geo)
        assert self.mc == 1 and self.flow.b_obj > 0
        assert self.act != "situ" or (self.sxp == 1 and not self.csplit), "situ's bands: a C tile's, not a part's"
        if kind == "down":
            assert self.slots == 2 and self.N == max(out, self.passes * self.vp * self.n_c), "C runs of whole words"
        assert not y_bfp16 or self.y_fits_bfp16, f"bfp16 rows of Y: {self.R}-row tiles, {self.n_c} values a row"

    @classmethod
    def of(cls, kind: str, region: object, *, cap: int, out: int, expert_halves: int = 2, act: str = "silu",
           situ_lb: float = 25.0, row_tiles: int = 0, a_pitch: int = 0, third: object = None,
           ablate: tuple[str, ...] = (), y_bfp16: bool = False) -> "ExpertGemmOperator":
        """The operator of a layer's slab region ("exp_gu" / "exp_down"; Inkling's "exp_gu<u>" / "exp_dn<u>";
        ``row_tiles``: a gate / up's rows an item, default all; ``third``: the region of the down's third part)."""
        (b,) = region.blocks
        assert not region.half, "an expert's input of whole K chunks"
        kw = {"act": act, "situ_lb": situ_lb} if act != "silu" else {}  # (the defaults left out: the designs' keys)
        if expert_halves != 2:
            kw["expert_halves"] = expert_halves
        if a_pitch:
            kw["a_pitch"] = a_pitch
        if third is not None:
            (t,) = third.blocks
            assert (t.fmt, t.R, t.G) == (b.fmt, b.R, 2 * (region.kc // 256)), "the third part's tiles"
            assert t.G * t.tiles == b.G * b.tiles, "the third part's rows"
            kw["third"] = third.K // t.G
        if kind == "gu" and region.qt:
            kw["qt"] = region.qt
        if y_bfp16:
            kw["y_bfp16"] = True
        return cls(kind=kind, fmt=b.fmt, R=b.R, row_tiles=row_tiles or b.tiles, G=b.G, K=region.K_in if kind == "gu" else region.K,
                   tile_bytes=region.tile_bytes, kc=region.kc, kc_group=region.kc_group, cap=cap, out=out, **kw,
                   **({"ablate": ablate} if ablate else {}))

    def get_kernel_src(self) -> str:
        return super().get_kernel_src() + _CHK.render(p=self.p, m=M, kt=KT)

    def _buffers(self, g: Geometry, lp: L1Plan) -> dict[str, tuple[int, int]]:
        """(the MAC cores' D objects: ``d_mac``; C objects of bfp16 blocks: ``y_bfp16``)"""
        out = super()._buffers(g, lp)
        out["D"] = (self.d_mac, out["D"][1])
        if self.c_blocks:
            out["C"] = (out["C"][0], g.m * g.n_c * 9 // 8)
        return out

    def _dq_buffers(self, g: Geometry, b_depth: int) -> dict[str, tuple[int, int]]:
        """(the down: a header slot set and scale workspace per half)"""
        out = super()._dq_buffers(g, b_depth)
        if self.kind == "down":
            out["ws"], out["hb"] = (2, out["ws"][1]), (2, out["hb"][1])
        return out

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    @property
    def a_width(self) -> int:
        """Columns of a token's A (``a_pitch``, else KA)."""
        return self.a_pitch or self.KA

    @property
    def a_slot(self) -> int:
        """bf16 units of a chunk's A (the 3 rows' tokens: panels of ``a_width`` columns)."""
        return CHUNK * self.a_width * 9 // 16

    @property
    def c_slot(self) -> int:
        """bf16 units of a chunk's C."""
        return CHUNK * self.N * 9 // 16 if self.c_bfp16 or self.c_blocks else CHUNK * self.N

    @functools.cached_property
    def y_fits_bfp16(self) -> bool:
        """(down) Whether ``y_bfp16`` can write its rows: the pack makes panels of 64 values from whole sub-block rows
        of 8, and the combine reads runs of whole words (a tile's, or where vp = 1 a pass's)."""
        packed = pack_plan(self.nm, self.n_out, self.n_c, self.tiles, self.R, self.slots)
        return self.n_c % 64 == 0 and not packed.halves and (self.vp == 1 or self.slots * self.R % 32 == 0)

    @property
    def c_row(self) -> int:
        """(down) bf16 units of a token's row in a C object."""
        return self.n_c * 9 // 16 if self.c_blocks else self.n_c

    @functools.cached_property
    def b0_words(self) -> int:
        """Words of block 0: one object of the weight channel's ObjectFifo."""
        return self.flow.b_obj

    @functools.cached_property
    def cb_words(self) -> int:
        """32-bit words of a column's control stream at most (``plan``)."""
        per = (2 * len(W_BDS) + 2 * len(A_BDS) + 2 * 2) * 6 + 4 * 3 + ctl.NEXT_WORDS
        if self.geo.qt:  # (weights in two parts: the second's block)
            per += ctl.NEXT_WORDS + 3
        return -(-(self.b0_words + self.cap * per + ctl.NEXT_WORDS + MARKER) // 16) * 16  # (+ an empty block)

    @property
    def a_strip(self) -> int:
        """bf16 units of a MAC row's A strip (its 64 tokens' panels; a chunk slot's group-major rows)."""
        return M * self.a_width * 9 // 16

    @property
    def a_pieces(self) -> int:
        """Pieces of a strip in the memtile's ring (``ring_pools``): equal parts of its k-tiles."""
        return next(n for n in (4, 2, 1) if self.KA // KT % n == 0)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (COLS * self.cb_words * 2,), bfloat16),
                ArgSpec("in", (COLS * self.cap * self.a_slot,), bfloat16),
                ArgSpec("out", (COLS * self.cap * self.c_slot,), bfloat16)]

    # ------------------------------------------------------------------
    # Host side: a chunk's tasks
    # ------------------------------------------------------------------

    def w_chains(self, half_bytes: int, third: int = 0) -> list[list[TensorAccessPattern]]:
        """A chunk's weight tasks as chains of taps (bf16 units from its expert's slab, the second half half_bytes
        after the first): "gu" per half one chain (a BD per K chunk, [pass, unit, tile, words]; a ``qt`` input's: its
        full chunks over the group's row tiles, then the tail tile's units); "down" one chain: the header units of both
        halves, then per slot its super-blocks of both halves ([pass, half, tile, words]; 2 super-blocks a slot: per
        slot and half [pass, super-block, tile, words], then the third part's tiles, ``third`` bytes from the slab, whole in
        every slot)."""
        tw, (nsl, sw) = self.tile_bytes // 2, self.fill_units
        nt, rs, eh = self.tiles, self.rt_stride, self.eh
        half = half_bytes // 2
        if self.kind == "gu":
            if self.geo.qt:  # (group stride: the group's row tiles' full chunks and its tail tile; a header unit: the
                # tail tile's for tile 0 (the others' slots its next units), then tile t's super-block, unit 1 + t:
                # ``dataflow.Dataflow._tail_bds``)
                qg, nf, tail, hu = self.geo.qg, self.n_full, self.tail, self.hdr_units
                assert nt == qg and (hu == 0 or (hu == 1 and tail == 1))
                gs = (qg * nf + 1) * tw
                return [[TensorAccessPattern((1, 1 << 30), h * half + k * tw, [self.ph, nsl, qg, sw], [gs, sw, nf * tw, 1])
                         for k in range(nf)] +
                        [TensorAccessPattern((1, 1 << 30), h * half + qg * nf * tw, [self.ph, hu + tail, qg, sw],
                                             [gs, sw, tail * sw, 1])] for h in range(eh)]
            g = self.kc_group
            return [[TensorAccessPattern((1, 1 << 30), h * half + k * tw, [self.ph, nsl, nt, sw],
                                         [nt * rs * tw, sw, rs * tw, 1]) for k in range(g)] for h in range(eh)]
        hu = self.hdr_units
        spg = self.nsb // self.G
        if spg > 1:  # (per slot and half its super-blocks)
            assert hu == 0
            n = nt // self.nsb  # (the third part's tiles of a pass)
            tail = [TensorAccessPattern((1, 1 << 30), third // 2, [self.ph, n, self.nsb, sw], [n * tw, tw, sw, 1])] \
                if self.third else []
            return [[tap for j in range(self.G) for tap in
                     [TensorAccessPattern((1, 1 << 30), h * half + j * spg * sw, [self.ph, spg, nt, sw],
                                          [nt * rs * tw, sw, rs * tw, 1]) for h in range(2)] + tail]]
        assert hu + self.G <= len(W_BDS), hu
        return [[TensorAccessPattern((1, 1 << 30), j * sw, [self.ph, 2, nt, sw], [nt * rs * tw, half, rs * tw, 1])
                 for j in range(hu + self.G)]]

    def a_taps(self) -> list[TensorAccessPattern]:
        """A chunk's A strips (bf16 units from its slot): MAC row r's 64 tokens, [piece, k-tile, token group, 8 k-steps'
        panels] (the memtile's walk lays them out in the MAC's pop order)."""
        n, kts = self.a_pieces, self.KA // KT
        return [TensorAccessPattern((1, 1 << 30), r * self.a_strip, [n, kts // n, M // 8, 8 * 36],
                                    [kts // n * 8 * 36, 8 * 36, self.a_width // 8 * 36, 1]) for r in range(MAC_ROWS)]

    def drain_taps(self, col0: int = 0) -> tuple[TensorAccessPattern, ...]:
        """A chunk's C drains (bf16 units from its slot), row 0's and rows 1 and 2's: a BD iterating over the chunk's C
        objects (per pass and object ``vp``): "gu" H panels [group][N / 8][36] (a pass: its 4 panels of the rows'
        groups; ``col0``: its outputs from that column of H's ``N``), "down" ``y_layout``'s mini-blocks (an object: its
        rows' tokens in runs of ``Y_BLOCK``, a mini-block of every object apart)."""
        if self.kind == "gu":
            g, w = self.N // 8 * 36, self.n_out // 8 * 36  # (a token group's panels, a C object's: a pass's or its half's)
            assert col0 % 8 == 0 and col0 + self.passes * self.n_out <= self.N, col0
            return tuple(TensorAccessPattern((1, 1 << 30), g0 * g + col0 // 8 * 36, [self.passes * self.halves, 1, n, w],
                                             [w, 0, g, 1]) for g0, n in ((0, M // 8), (M // 8, 2 * M // 8)))
        assert col0 == 0
        row, objects = self.c_row, self.passes * self.vp  # (an object's row: n_c values, the columns past n_out junk)
        block = objects * Y_BLOCK * row  # (a mini-block of Y)
        return tuple(TensorAccessPattern((1, 1 << 30), t0 // Y_BLOCK * block, [objects, 1, n // Y_BLOCK, Y_BLOCK * row],
                                         [Y_BLOCK * row, 0, block, 1]) for t0, n in ((0, M), (M, 2 * M)))

    @functools.cached_property
    def a_bds(self) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
        """The A strips' two BD sets, and whether a chunk's strips can be pushed with the weights of the chunk before it
        (``ahead``: they then follow that chunk's last pass into the memtile's ring). That takes a set beside the weight
        tasks' BDs (``W_BDS`` they leave, and the sequence's own, free once block 0 ran), and chunks long enough that the
        set's last chunk has its strips in the memtile once its weights have left the shim (the weights on their way: the
        memtile's two objects of 4 k-tiles, the cores' FIFOs)."""
        free = (*W_BDS[sum(map(len, self.w_chains(2))):], 0)[:len(A_BDS)]
        ahead = (len(free) == len(A_BDS)
                 and (self.passes - 1) * (self.KA // KT) >= 2 * 4 + self.b_depth + D_DEPTH + self.d_mac)
        return A_BDS, free if ahead else W_BDS[:len(A_BDS)], ahead

    def bodies(self, half_bytes: int, *, col0: int = 0, third: int = 0,
               parts: tuple[tuple[int, int], ...] = ()) -> list[ctl.Template]:
        """What the chunks' blocks are made of (``_native.moe_expert_streams``' order; ``ctl.template``; bases: 0 the
        expert's slab, 1 the chunk's C slot, 2 its A slot, 3 the marker panel): the weight tasks (``w_chains``) to the
        column, to both of a pair; the A strips in each set of ``a_bds``, rows 1 and 2's the marker or not; the drains in
        set 0 and 1, not the column's last ones and its last ones (their pushes with a token), without rows 1 and 2's and
        with them; then the weights' later parts (``parts``: per part its first byte after the slab, its passes)."""

        def body(tasks: list[tuple[tuple[int, int], list[tuple[int, int, int, dict]], dict]]) -> ctl.Template:
            """The packets of tasks: channel, chain of BDs (id, base, offset, ``ctl.bd_words``' arguments), the push's."""
            out: list[int] = []
            slots: list[tuple[int, int, int, int]] = []
            for channel, chain, how in tasks:
                for i, (bd, base, offset, kw) in enumerate(chain):
                    slots.append((len(out) + 3, len(out) + 4, base, offset))
                    after = chain[i + 1][0] if i + 1 < len(chain) else None
                    out += ctl.bd_packets(bd, ctl.bd_words(0, next_bd=after, **kw))
                out += ctl.push(*channel, chain[0][0], **how)
            return ctl.template(out, slots)

        def weights(packet: int, start: int, passes: int) -> ctl.Template:
            ids = iter(W_BDS)
            chains = [[TensorAccessPattern(tap.tensor_dims, tap.offset, [passes, *tap.sizes[1:]], tap.strides)
                       for tap in chain] for chain in self.w_chains(half_bytes, third)]
            return body([((txn.MM2S, 1), [(next(ids), 0, start + 2 * tap.offset - self.hdr_skip, {"tap": tap, "packet": packet})
                                          for tap in chain], {"repeat": passes}) for chain in chains])

        def inputs(ids: tuple[int, ...], active: bool) -> ctl.Template:
            marker = TensorAccessPattern((1, 36), 0, [1, 1, 1, 36], [0, 0, 0, 1])
            strips = [(bd, 2, 2 * tap.offset, {"tap": tap}) if r == 0 or active else (bd, 3, 0, {"tap": marker})
                      for r, (bd, tap) in enumerate(zip(ids, self.a_taps()))]
            return body([((txn.MM2S, 0), strips, {"repeat": self.a_pieces})])

        def drains(i: int, last: bool, active: bool) -> ctl.Template:
            return body([((txn.S2MM, ch), [(C_BDS[i][ch], 1, 2 * tap.offset, {"tap": tap, "release": (LOCKS[i], 1)})],
                          {"repeat": tap.sizes[0], "token": last})
                         for ch, tap in enumerate(self.drain_taps(col0)[:1 + active])])

        no_yes = (False, True)
        parts = parts or ((0, self.ph),)
        assert sum(n for _, n in parts) == self.ph, (parts, self.ph)
        first, *later = ([weights(x, *part) for x in (ctl.XID, ctl.PAIR)] for part in parts)
        return [*first, *(inputs(ids, ac) for ids in self.a_bds[:2] for ac in no_yes),
                *(drains(i, la, ac) for i in (0, 1) for la in no_yes for ac in no_yes), *(b for part in later for b in part)]

    def blocks(self, half_bytes: int, *, col0: int = 0, third: int = 0,
               parts: tuple[tuple[int, int], ...] = ()) -> _native.CtlBlocks:
        """What the streams are made of (``bodies``; a wait in the weights' first BD)."""
        key = (half_bytes, col0, third, parts)
        if key not in self._blocks:
            self._blocks[key] = ctl.blocks(self.bodies(half_bytes, col0=col0, third=third, parts=parts),
                                           b0_words=self.b0_words, bds=BLOCK_BDS, wait_bd=W_BDS[0])
        return self._blocks[key]

    def streams(self, plan: Plan, *, slab: int, half_bytes: int, a: int, c: int, out: np.ndarray, at: int,
                stride: int = 0, runs: np.ndarray | None = None, col0: int = 0, third: int = 0,
                parts: tuple[tuple[int, int], ...] = ()) -> list[tuple[int, int]]:
        """The control streams of ``plan``'s chunks, column c's into out[c] (uint32, (COLS, ``cb_words``): the first
        argument, at device address ``at``), the marker panel at each column's end; ``a``, ``c``: the device addresses
        of the A and C arguments (column c's chunk k: slot c cap + k). Expert e's weights: at device address slab + e
        stride, its second half ``half_bytes`` on (stride: default 2 ``half_bytes``; Inkling's: the units' run), or at
        slab + runs[e] (an image of an expert pool: its slot's or staging run, ``moe.pool``). ``col0``: a gate / up's
        first column of H (``drain_taps``); ``parts``: its passes from several places, (bytes after the slab, passes) each,
        by default all from the slab; ``third``: a down's third part, bytes after the slab. Returns the byte ranges of
        the argument it wrote (offset, bytes)."""
        objects = self.passes * self.vp * self.halves  # (C objects per drain channel and chunk)
        assert 2 * objects <= MAX_REPEAT, "a chunk's drains beyond its lock's range"
        words = _native.moe_expert_streams(
            self.blocks(half_bytes, col0=col0, third=third, parts=parts), plan.chunks, slab=slab,
            stride=stride or 2 * half_bytes, runs=None if runs is None else np.ascontiguousarray(runs, np.int64),
            a=a, a_slot=2 * self.a_slot, c=c, c_slot=2 * self.c_slot, m=M, objects=objects,
            marker=MARKER, locks=LOCKS, ahead=self.a_bds[2], waits=self.waits(plan), parts=max(len(parts), 1), out=out, at=at)
        n = 4 * self.cb_words
        return [r for i, w in enumerate(words) for r in ((i * n, 4 * w), ((i + 1) * n - 4 * MARKER, 4 * MARKER))]

    @functools.cached_property
    def stagger(self) -> int:
        """Block 0's waits (``ctl.blocks``) between the starts of two pairs of columns: about a quarter of a chunk (its D
        tiles at the stream's 8 bytes a cycle, 14.4 GB/s, and a tenth)."""
        tiles = self.passes * self.vp * self.slots * self.halves * self.KA // KT
        return round(1.1 / 4 * tiles * self.nm * KT * 9 / 8 / 14.4e9 / (ctl.wait_words(self.b0_words) * ctl.WORD_S))

    def marks(self, plan: Plan, a: np.ndarray) -> None:
        """(host) The markers of ``plan``'s strips in the A argument (its host view, bytes), which a gate / up's need
        before it runs (the gathered inputs: a down's A has those that its gate / up wrote)."""
        _native.moe_marks(plan.chunks, a, slot=2 * self.a_slot, group=8 * self.a_width * 9 // 8)

    def waits(self, plan: Plan) -> int:
        """``stagger``, or 0 for a plan of few chunks with all rows active (``STAGGER_FROM``)."""
        return self.stagger if int((plan.sizes > M).sum(1).max()) >= self.STAGGER_FROM else 0

    # ------------------------------------------------------------------
    # The down's outputs (Y)
    # ------------------------------------------------------------------

    @property
    def y_layout(self) -> tuple[int, int, int, int, int]:
        """(down) Y: a chunk slot of passes vp CHUNK row values as CHUNK / ``Y_BLOCK`` mini-blocks [passes][vp]
        [``Y_BLOCK``][row]; (passes, vp, tiles, run, row): per pass p and C object v the mini-block's tokens' rows of
        ``row`` values (``n_c``), of which the first tiles x run (tile t: run values of the object's slots,
        ``GemmQOperator.slots``). The output o = p tiles vp run + t vp run + v run + r of the slot's token k is at
        ((k // ``Y_BLOCK`` passes vp + p vp + v) ``Y_BLOCK`` + k % ``Y_BLOCK``) row + t run + r. ``y_bfp16``: each 8
        values a bfp16ebs8 block of 9 bytes, so a row is 9 row / 8 bytes."""
        assert self.kind == "down"
        return self.passes, self.vp, self.tiles, self.slots * self.R, self.n_c

    def y_rows(self, y: np.ndarray) -> np.ndarray:
        """(host) Chunk slots of Y (..., c_slot) -> their tokens' outputs in order (..., CHUNK, passes vp tiles run): the
        elements of ``y``, or with ``y_bfp16`` (the slots' bytes) the blocks' float32 values."""
        passes, vp, tiles, run, row = self.y_layout
        if self.c_blocks:
            b = np.ascontiguousarray(y).view(np.uint8)
            y = bfp16.block_values(b.reshape(*y.shape[:-1], -1, 9)).reshape(*y.shape[:-1], -1)
        blocks = (CHUNK // Y_BLOCK, passes, vp, Y_BLOCK)
        v = y[..., :passes * vp * CHUNK * row].reshape(*y.shape[:-1], *blocks, row)[..., :tiles * run]
        v = v.reshape(*y.shape[:-1], *blocks, tiles, run)
        nd = v.ndim  # (mini-block, pass, object, token, tile, run -> mini-block, token, pass, tile, object, run)
        order = (*range(nd - 5), nd - 3, nd - 5, nd - 2, nd - 4, nd - 1)
        return v.transpose(order).reshape(*y.shape[:-1], CHUNK, passes * vp * tiles * run)

    # ------------------------------------------------------------------
    # The design
    # ------------------------------------------------------------------

    def get_mlir_artifact(self) -> Module:
        MR, m, n, cap = self.nrows, self.m, self.nm, self.cap
        i32, u8 = np.int32, np.uint8
        df = self.flow
        cb, down = self.c_bfp16, self.kind == "down"
        B_l2_ty = np.ndarray[(df.b_obj,), np.dtype[i32]]
        B_l1_ty = np.ndarray[(df.b_l1,), np.dtype[i32]]
        D_ty = np.ndarray[(n * KT * 9 // 8,), np.dtype[u8]]
        strip = m * self.KA * 9 // 16  # (a row's A strip, bf16 units)
        A_l2_ty = np.ndarray[(MR * strip,), np.dtype[bfloat16]]
        A_l1_ty = np.ndarray[(df.a_l1,), np.dtype[bfloat16]]
        flat = cb or self.c_blocks
        c_elems = m * self.c_row if self.c_blocks else df.c_l1
        C_l1_ty = np.ndarray[(c_elems,) if flat else (m, self.n_c), np.dtype[bfloat16]]
        C12_ty = np.ndarray[((MR - 1) * c_elems,) if flat else ((MR - 1) * m, self.n_c), np.dtype[bfloat16]]
        acc_ty = np.ndarray[(m // 2 if self.csplit else m, n), np.dtype[bfloat16]]  # (csplit: a tile's first half)
        sx_ty = np.ndarray[(m * n // 2 // self.sxp,), np.dtype[bfloat16]]
        dqb = self._dq_buffers(self.geo, self.plan.b_depth)
        ws_ty = np.ndarray[(dqb["ws"][1] // 2,), np.dtype[bfloat16]]
        hb_ty = np.ndarray[(dqb["hb"][1] // 2,), np.dtype[bfloat16]]

        p = self.p
        k_zero = Kernel(f"{p}_zero", "kernel.o", [acc_ty])
        nbr = np.int32  # (a strip's valid bands: ``chk``'s)
        k_silu = Kernel(f"{p}_{self.act}", "kernel.o", [*[acc_ty] * self.halves, C_l1_ty, sx_ty, np.int32,
                                                         *[np.int32] * (self.halves - 1), nbr]) if self.silu else None
        dk = slot(self.fmt).qd_kernels(self, lambda name, args: Kernel(f"{p}_{name}", "kernel.o", args),
                                       B_l1_ty=B_l1_ty, ws_ty=ws_ty, hb_ty=hb_ty, D_ty=D_ty)
        k_mm = (Kernel(f"{p}_mm2", "kernel.o", [A_l1_ty, D_ty, acc_ty, acc_ty, nbr]) if self.pingpong else
                Kernel(f"{p}_mm", "kernel.o", [A_l1_ty, D_ty, acc_ty, nbr]))
        k_pack = Kernel(f"{p}_pack2", "kernel.o", [acc_ty, acc_ty, C_l1_ty, nbr]) if self.c_pack else None
        pn = [ScratchpadParameter(f"{N_PARAM}{c}", i32) for c in range(COLS)]
        fl_ty = np.ndarray[(16,), np.dtype[i32]]
        k_chk = Kernel(f"{p}_chk", "kernel.o", [A_l1_ty, fl_ty])

        # B: the column's packet-switched MM2S1 -> memtile -> the dequantizing core
        b_l3 = [ObjectFifo(B_l2_ty, name=f"egB_{c}", depth=2, from_stream_per_cons=df.b_wdims,
                           transport=Transport.dma(Packet(ctl.XID))) for c in range(COLS)]
        b_l1 = [b_l3[c].cons(port=Port.dma(B_CH)).forward(obj_type=B_l1_ty, name=f"egB1_{c}", depth=self.b_depth,
                                                          tile=Tile(c, 1), to_stream=df.b_rdims) for c in range(COLS)]
        d_f = [ObjectFifo(D_ty, name=f"egD_{c}", depth=D_DEPTH) for c in range(COLS)]
        # A: the column's 3 strips as one memtile object (the strips' panels re-laid per strip), split to the rows,
        # each part resent per pass and slot
        # (a split writes its input per part: the walk of one strip)
        a_wdims = [((self.KA // KT) * (m // 16), 8 * 72), (2, 36), (8, 72), (36, 1)]
        a_l3 = [ObjectFifo(A_l2_ty, name=f"egA_{c}", depth=1, from_stream_per_cons=stream_walk(strip, a_wdims))
                for c in range(COLS)]
        rep = self.passes * self.G
        a_l1 = [a_l3[c].cons(port=Port.dma(A_CH)).split([strip * r for r in range(MR)], tile=Tile(c, 1), depths=[2] * MR,
                                      obj_types=[A_l1_ty] * MR, names=[f"egA1_{c}_{r}" for r in range(MR)],
                                      repeat_counts=[rep] * MR if rep > 1 else None) for c in range(COLS)]
        # C: row 0's objects straight to the shim, rows 1 and 2's joined in the memtile (whole objects: rows of n_c)
        c0 = [ObjectFifo(C_l1_ty, name=f"egC0_{c}", depth=self.c_depth) for c in range(COLS)]
        c12, c_l1 = [], [list(c0), [], []]
        # (the memtile: the A object, two weight objects, the join's C objects; one of those where two do not fit:
        # Inkling's hidden 2304, an A object of 486 KB)
        mem = 2 * MR * strip + 2 * 4 * df.b_obj
        c12_depth = 2 if mem + 2 * 2 * (MR - 1) * c_elems <= MEMTILE_BYTES else 1
        for c in range(COLS):
            f = ObjectFifo(C12_ty, name=f"egC_{c}", depth=c12_depth)
            c12.append(f)
            parts = f.prod().join([c_elems * i for i in range(MR - 1)], obj_types=[C_l1_ty] * (MR - 1),
                                  names=[f"egC1_{c}_{r}" for r in range(1, MR)], depths=[self.c_depth] * (MR - 1),
                                  tile=Tile(c, 1))
            for r in range(1, MR):
                c_l1[r].append(parts[r - 1])

        passes, planes, nsb = self.passes, self.hdr_units, self.nsb
        assert not self.third or dk.units, "a third part: tiles of units"
        two = down  # (the halves' headers both held, ``hb`` / ``ws`` per half)

        halves = self.halves

        def dq_tiles(bf, dfo, dq, ws, sb, ex):  # (a super-block's k-tiles; halves: two D objects each)
            for kt in range_(4):
                b = bf.acquire(1)
                for h in range(halves):
                    d = dfo.acquire(1)
                    dq(b, ws, d, sb, kt, *([h] if halves > 1 else []), *ex)
                    dfo.release(1)
                bf.release(1)

        def dq_unit(bf, dfo, sbk, dq, ws, hb, sb, ex, kts=None):  # (a super-block unit: one weight object for its k-tiles)
            b = bf.acquire(1)
            sbk(b, ws, hb, sb)
            for kt in range_(4) if kts is None else kts:
                for h in range(halves):
                    d = dfo.acquire(1)
                    dq(b, ws, d, sb, kt, *([h] if halves > 1 else []), *ex)
                    dfo.release(1)
            bf.release(1)

        kerns = [(n, k) for n, k in (("hdr", dk.hdr), ("dq", dk.dq), ("sb", dk.sb), ("chunk", dk.chunk), ("qt", dk.qt))
                 if k is not None]  # (the Worker's kernel arguments)
        n_ex = int(dk.ex_ty is not None) + 2 * int(dk.tables is not None)

        def dq_fn(bf, dfo, prm, *rest):
            named = dict(zip([n for n, _ in kerns], rest))
            hdr, dq, sbk, chunk, qtk = named.get("hdr"), named["dq"], named.get("sb"), named.get("chunk"), named.get("qt")
            ex = tuple(rest[len(rest) - n_ex:])
            ws0, hb0, *wb = rest[len(kerns):len(rest) - n_ex]
            ws1, hb1 = wb if two else (None, None)
            nk = prm.read() & 0xFF  # (the column's chunks: ``N_PARAM``)
            for _ in range32(nk):
                for _ in range_(passes):
                    if self.third:  # (per slot its super-blocks of both halves, its k-tiles of the third part's)
                        for j in range(self.G):
                            for _ in range_(2 * (nsb // self.G)):
                                dq_unit(bf, dfo, sbk, dq, ws0, hb0, j, ex)
                            dq_unit(bf, dfo, sbk, dq, ws0, hb0, j, ex, kts=range(j * 4 // self.G, (j + 1) * 4 // self.G))
                        continue
                    if dk.units:  # (per super-block its unit: of the gate / up's half, or each down half's)
                        if two:
                            for sb in range_(nsb):
                                for hb, ws in ((hb0, ws0), (hb1, ws1)):
                                    dq_unit(bf, dfo, sbk, dq, ws, hb, sb, ex)
                            continue
                        if self.geo.qt:  # (a qt input: its full chunks' units, then the tail's)
                            for _ in range(self.n_full):
                                for sb in range_(nsb):
                                    dq_unit(bf, dfo, sbk, dq, ws0, hb0, sb, ex)
                            for sb in range_(self.tail):
                                dq_unit(bf, dfo, sbk, dq, ws0, hb0, sb, ex)
                            continue
                        for sb in range_(nsb):
                            dq_unit(bf, dfo, sbk, dq, ws0, hb0, sb, ex)
                        continue
                    if not two:
                        for k in range(self.n_kc):
                            tail = bool(self.tail) and k == self.n_kc - 1  # (a qt input's tail: its super-blocks)
                            for pl in range(planes):
                                for kt in range_(4):
                                    b = bf.acquire(1)
                                    hdr(b, hb0 if dk.collect else ws0, *([pl] if dk.unit else []), kt)
                                    bf.release(1)
                            if tail and qtk is not None:  # (the tail tile's records to super-block 0's rows)
                                qtk(hb0)
                            if chunk is not None:
                                chunk(hb0, ws0)
                            for sb in range_(self.tail if tail else nsb):
                                if sbk is not None:
                                    sbk(hb0, ws0, sb)
                                dq_tiles(bf, dfo, dq, ws0, sb, ex)
                        continue
                    for pl in range(planes):  # (the halves' header units, in turn: ``w_chains``' order)
                        for hb, ws in ((hb0, ws0), (hb1, ws1)):
                            for kt in range_(4):
                                b = bf.acquire(1)
                                hdr(b, hb if dk.collect else ws, *([pl] if dk.unit else []), kt)
                                bf.release(1)
                    if chunk is not None:
                        chunk(hb0, ws0)
                        chunk(hb1, ws1)
                    for sb in range_(nsb):  # (G = nsb: a slot per super-block, both halves')
                        for hb, ws in ((hb0, ws0), (hb1, ws1)):
                            if sbk is not None:
                                sbk(hb, ws, sb)
                            dq_tiles(bf, dfo, dq, ws, sb, ex)

        c_pack, silu, pingpong = self.c_pack, self.silu, self.pingpong

        assert c_pack or silu, "C written by an epilogue after the k-tiles"
        assert halves == 1 or (silu and not pingpong)
        n_kt = self.KA // KT

        def mac_fn(dfi, af, cf, zero, mm, prm, chk, fl, *extra):
            # (fl: the strip's valid bands (0: inactive), the same or at least 1)
            def tile(src, dst, first):  # (a k-tile: the first of a slot finds its strip's valid bands)
                d = dfi.acquire(1)
                a = af.acquire(1)
                if first:
                    chk(a, fl)
                mm(a, d, src, *([dst] if dst is not None else []), fl[1])
                af.release(1)
                dfi.release(1)

            nk = prm.read() & 0xFF  # (the column's chunks: ``N_PARAM``)
            if halves > 1:  # (a planar SiLU group: one A k-tile for both halves' D objects, a C tile and object each)
                accs = (extra[1], extra[3])
                for _ in range32(nk):
                    for _ in range_(passes):
                        for acc in accs:
                            zero(acc)
                        for first in (True, False):
                            for _ in range_(1 if first else n_kt - 1):
                                a = af.acquire(1)
                                if first:
                                    chk(a, fl)
                                for acc in accs:
                                    d = dfi.acquire(1)
                                    mm(a, d, acc, fl[1])
                                    dfi.release(1)
                                af.release(1)
                        with if_(arith.cmpi(arith.CmpIPredicate.ne, fl[0], arith.constant(T.i32(), 0))):
                            for h in range(halves):
                                c = cf.acquire(1)
                                extra[0](*accs, c, extra[2], 0, h, fl[0])
                                cf.release(1)
                return
            for _ in range32(nk):
                for _ in range_(passes):
                    for _ in range_(self.vp):
                        for s_ in range(self.slots):
                            acc = extra[1 + s_] if c_pack else extra[1]
                            zero(acc)
                            if pingpong:  # (acc -> accb -> acc: an even k-tile count ends in acc)
                                tile(acc, extra[3], True)
                                tile(extra[3], acc, False)
                                for _ in range_(n_kt // 2 - 1):
                                    tile(acc, extra[3], False)
                                    tile(extra[3], acc, False)
                                continue
                            tile(acc, None, True)
                            for _ in range_(n_kt - 1):
                                tile(acc, None, False)
                        with if_(arith.cmpi(arith.CmpIPredicate.ne, fl[0], arith.constant(T.i32(), 0))):
                            c = cf.acquire(1)
                            if silu:
                                extra[0](extra[1], c, extra[2], 0, fl[0])
                            else:
                                extra[0](*extra[1:1 + self.slots], c, fl[0])
                            cf.release(1)

        workers = []
        for c in range(COLS):
            bufs = [Buffer(ws_ty, name=f"eg_ws_{c}"), Buffer(hb_ty, name=f"eg_hb_{c}")]
            if two:
                bufs += [Buffer(ws_ty, name=f"eg_ws1_{c}"), Buffer(hb_ty, name=f"eg_hb1_{c}")]
            if dk.ex_ty is not None:
                bufs.append(Buffer(dk.ex_ty, name=f"eg_ex_{c}"))
            if dk.tables is not None:  # (a lookup table's two copies, in two regions: ``_place_plan``)
                bufs += [Buffer(dk.tables[0], name=f"eg_{key}_{c}", initial_value=t)
                         for key, t in zip(("tab", "tabb"), table_copies(dk.tables[1]))]
            workers.append(Worker(dq_fn, [b_l1[c].cons(), d_f[c].prod(), pn[c], *(k for _, k in kerns), *bufs],
                                  tile=Tile(c, 2), stack_size=2048, dynamic_objfifo_lowering=True))
            for r in range(MR):
                if silu:
                    extra = [k_silu, Buffer(acc_ty, name=f"eg_acc_{c}_{r}"), Buffer(sx_ty, name=f"eg_sx_{c}_{r}")]
                    if pingpong or halves > 1:
                        extra.append(Buffer(acc_ty, name=f"eg_accb_{c}_{r}"))
                    if self.csplit:  # (the tiles' second halves: the kernels reach them 16 KB on)
                        extra += [Buffer(acc_ty, name=f"eg_{h}_{c}_{r}") for h in ("acch", "accbh")]
                elif c_pack:
                    extra = [k_pack] + [Buffer(acc_ty, name=f"eg_acc{'b' if s_ else ''}_{c}_{r}")
                                        for s_ in range(self.slots)]
                d_in = d_f[c].cons(self.d_mac if self.d_mac > D_DEPTH else None)
                workers.append(Worker(mac_fn, [d_in, a_l1[c][r].cons(), c_l1[r][c].prod(), k_zero, k_mm, pn[c],
                                               k_chk, Buffer(fl_ty, name=f"eg_fl_{c}_{r}"), *extra],
                                      tile=Tile(c, 3 + r), stack_size=self.mac_stack, dynamic_objfifo_lowering=True))

        n_cb, n_a, n_c = COLS * self.cb_words * 2, COLS * cap * self.a_slot, COLS * cap * self.c_slot

        def seq(CB, A, C, bh, ah, ch0, ch12):
            sync_parameters()
            for c in range(COLS):
                for reg, val in ctl.ROUTE:
                    npu_write32(reg, val, column=c, row=0)
                for lk in LOCKS:  # (chunks 0 and 1 acquire 1: ``streams``)
                    npu_write32(txn.SHIM_LOCK0 + 16 * lk, 1, column=c, row=0)
                for ch in (0, 1):  # (the drains' tokens to the controller)
                    npu_maskwrite32(txn.CTRL[txn.S2MM][ch], txn.CONTROLLER_ID << 8, 0x1F00, column=c, row=0)
                npu_maskwrite32(MEM_S2MM_CTRL + 8 * A_CH, 1 << 16, 3 << 16, column=c, row=1)  # (A: finish on TLAST)
                if any(a.startswith("ev_") for a in self.ablate):  # (the cores' performance counters)
                    stall = EVENT_MEMORY_STALL if "memstall" in self.ablate else EVENT_LOCK_STALL
                    mc = [int(a[3:]) for a in self.ablate if a.startswith("mc_")]  # (memory-module events)
                    for r in range(1 + MAC_ROWS):
                        for reg, val in window_counter_writes(stall=stall, memory_events=mc):
                            npu_write32(reg, val, column=c, row=2 + r)
            tg = TaskGroup()
            for c in range(COLS):
                bh[c].fill(CB, TensorAccessPattern((n_cb,), 2 * c * self.cb_words, [1, 1, 1, 2 * self.b0_words],
                                                   [0, 0, 0, 1]), packet=(0, ctl.CID), group=tg)
            tg.finish()
            for c in range(COLS):  # (the last chunk's drains: their tokens)
                for ch in (0, 1):
                    _npu_sync(_as_i32(c), _as_i32(0), _as_i32(txn.S2MM), _as_i32(ch), _as_i32(1), _as_i32(1))

        bf = np.dtype[bfloat16]
        rt = Runtime(seq, [np.ndarray[(n_cb,), bf], np.ndarray[(n_a,), bf], np.ndarray[(n_c,), bf],
                           [b_l3[c].prod(tile=Tile(c, 0), port=Port.dma(1)) for c in range(COLS)],
                           [a_l3[c].prod(tile=Tile(c, 0), port=Port.dma(0)) for c in range(COLS)],
                           [c0[c].cons(tile=Tile(c, 0), port=Port.dma(0)) for c in range(COLS)],
                           [c12[c].cons(tile=Tile(c, 0), port=Port.dma(1)) for c in range(COLS)]])
        module = Program(NPU2(), rt, workers=workers).resolve_program()
        layout = self._l1_layout()
        if layout is not None:
            roles = {"egA1": "A", "egB1": "B", "egC1": "C", "egC0": "C", "egD": "D"}

            def worker_buffer(name: str) -> int | None:  # eg_<role>_<col>[_<row>] (ws1, hb1: the second half's)
                role = name.split("_")[1] if name.startswith("eg_") else None
                i = int(role in ("ws1", "hb1"))
                role = role[:-1] if i else role
                return layout[role][i] if role in layout and i < len(layout[role]) else None

            def fifo(name: str, depth: int) -> list[int] | None:
                pool = layout.get(roles.get(name.split("_")[0], ""))
                return pool and pool[:depth]  # (the dequantizing core's D pool is the shorter one)

            pin_l1_buffers(module, fifo=fifo, buffer=worker_buffer)
        else:  # (placed: ``packet_flow``)
            pin_l1_buffers(module, fifo=lambda name, depth: None)
        ring_pools(module, {f"egA_{c}" for c in range(COLS)}, self.a_pieces)
        for c in range(0, COLS, 2):  # (a pair's weights)
            packet_flow(module, ctl.PAIR, (c, 0), ctl.CHANNEL, [(c, 1, B_CH), (c + 1, 1, B_CH)])
        return module

"""The DiT overlay's static design: compiled once, run by host-built transactions (``seq``) for every GEMM of a
diffusion transformer whose activations live in DDR (MOSS-Image's: 8320 tokens x 3072 channels at 1024² with CFG).

The flows are the vision overlay's (``vision.design``): column c's memtile holds a strip of tokens, core (c, r) computes
core row r's output channels for them, row r's B stream (shim ``B_SHIM[r]`` MM2S 1, broadcast to the row's 8 cores)
carries the commands and the row's weights, A objects come from memtile c's MM2S r, a core's outputs go to memtile c's
S2MM r, DDR <-> memtile through shim c's MM2S 0 / S2MM 0 and memtile channels 4, and memtile channel 5 loops back to
itself (the gate: lock handovers, a word a BD); core (c, r)'s MM2S 1 streams the code pages that came in its B slots into
its own TileControl (``paging.loop_flow``, ``core``). What differs is what streams: every tensor is in DDR, the memtile holds
a GEMM's A strip (the column's tokens over all of K, ``gemm``) and rings that relay the outputs to DDR and the
residuals from it, so its channels' tasks hand data over by their own locks (``MEM_LOCKS``) instead of the vision
overlay's per-op gates.

Core L1 (pinned, ``L1``; four 16 KB regions): the C tile (m <= 96 tokens x ``PASS`` 128 channels bf16, or x 64 fp32;
its halves, the even and odd 16-channel blocks (fp32: the token halves), at the end of region 0 and the start of region
1: the MAC alternates between them, so that a block's C stores and the next block's C loads never meet in one region),
the stack, the output ring's two slots and the record around it (regions 0, 1), the pager's state words, the
command workspace; A
slot s and B slot s in opposite regions (A slot 0 + B slot 1 in region 2, A slot 1 + B slot 0 in region 3): a k-tile
whose A and B are in slots of the same index reads them from two regions (the host keeps the parity with junk A objects:
``gemm.Gemm.junk``). A B slot is two halves of ``Q`` / 2 bytes, each its own BD and lock count (the chain: slot 0's
halves, then slot 1's): a command, a header or a k-tile of 128 channels takes a whole slot, a GEMM of 64-channel passes
a half per k-tile, alternating between the slots (``core``: so that its A and B are always in opposite regions).

Objects: an A object is ``A_OBJ`` bytes, 6 bands of 16 tokens x a k-tile of 64 (bfp16 panels [band][k-step 8][half
2]): one k-tile at m 96, two at m 48; a B slot ``Q`` bytes, a k-tile of a pass's 128 output channels (bfp16 panels
[16-channel block 8][k-step 8][half 2], ``gemm/mac.py``'s pop order; 64-channel passes: two k-tiles, one a half); an
output chunk ``OCH`` bytes: a band's bfp16 panels of a pass (16 tokens x 128 channels), or a row block of the bf16 C
tile (8 tokens x 128 channels, two 64-channel halves of 1024 B, each then 128 B of padding).
"""

from typing import ClassVar

import numpy as np
from aie.dialects._aie_enum_gen import DMAChannelDir
from aie.helpers.taplib import TensorAccessPattern as TAP
from aie.iron import (
    Acquire,
    Bd,
    Buffer,
    DmaChannel,
    Flow,
    Kernel,
    Lock,
    Program,
    Release,
    Runtime,
    TileDma,
    Worker,
)
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from .. import txn
from ..operators import paging
from ..operators.base import ArgDirection, ArgSpec, ArtcOperator
from ..operators.design import COLS, ROWS
from . import core

KT = 64  # k of a k-tile
PASS = 128  # output channels of a pass (an attention head)
BANDS = 6  # bands of 16 tokens in an A object
A_OBJ = BANDS * 16 * KT * 9 // 8  # 6912 B
Q = PASS * KT * 9 // 8  # 9216 B: a B slot
OCH = 16 * PASS * 9 // 8  # 2304 B: an output chunk
RB_BYTES = 8 * PASS * 2  # 2048 B: a bf16 row block (8 tokens x 128 channels) in its chunk
NO = 2  # output slots
M_BF16 = 96  # the C tile's most tokens (bf16 x 128 channels, fp32 x 64)
C_BYTES = M_BF16 * PASS * 2  # 24576 B
C_HALF = C_BYTES // 2  # (the halves' distance)
STACK = 1280  # (the group norm's prologue, ``core``'s K_GNA, needs ~1.2 KB)
WS = 1792  # the command workspace (``core.CMD_WORDS`` words, then the pass's vectors)
REC = 4 * M_BF16  # the record (fp32 per token: the residual epilogue's sums of x'^2, a norm GEMM's 1 / rms)
B_SHIM = (0, 2, 4, 6)
L_SEND, L_DONE, L_WAKE = 8, 9, 10  # (core locks of the pages: ``paging``)
# pinned L1 offsets: region 0 the stack, output slot 0, the record, the pager's state words (ext), C's first half (its
# end); region 1 C's second half, output slot 1, the workspace; regions 2 and 3 the A / B slots (``AB``)
L1 = {"stack": 0, "o0": STACK, "rec": STACK + OCH, "ext": 0x4000 - C_HALF - 64, "c": 0x4000 - C_HALF,
      "o1": 0x4000 + C_HALF, "ws": 0x4000 + C_HALF + OCH, "r2": 0x8000, "r3": 0xC000}
AB = {"a0": 0x8000, "b1": 0x8000 + A_OBJ, "a1": 0xC000, "b0": 0xC000 + A_OBJ}
# attention (``core``'s K_ATTN): a pass's scratch in its junk A object (a pair's fp32 S [key panel 8][row block 2][64],
# its P panels [key panel 8][row block 2], l fp32 [row block 6][64]); Q's pairs ATT_QP bytes apart
ATT = {"s": 0, "p": 4096, "l": 4096 + 16 * 72}
ATT_QP = 32 * 72
assert ATT["l"] + 6 * 64 * 4 <= A_OBJ and 3 * ATT_QP == A_OBJ and all(v % 64 == 0 for v in ATT.values())
assert L1["rec"] + REC <= L1["ext"] and L1["ws"] + WS <= 0x8000 and AB["b1"] + Q <= 0xC000 and AB["b0"] + Q <= 0x10000
assert all(v % 64 == 0 for v in (*L1.values(), *AB.values()))

# memtile (per column, ``MEMTILE`` bytes): the A strip from 0 (``SEG`` segments of its k-tiles, each [band][k-step]
# [half] panels: a segment of the next strip fills as soon as every core row's last pass has read it), a norm GEMM's
# statistics object after it (``A_OBJ`` bytes); the gate's
# landing words at the top (``GATE``), below them the output rings (``out_ring``: per core row nr chunks, as deep as a
# dispatch's GEMMs leave room for: a pass's outputs land there while the drain catches up) or a residual GEMM's areas
# (``seq.Area``: per core row a pass's residual objects, then its outputs in the same bytes)
MEMTILE = 512 * 1024
GATE = MEMTILE - 64
NR_MAX = 8  # chunks of an output ring at most (``gemm.Gemm.max_nr``)
SEG = 4  # segments of an A strip at most (fewer where its objects do not divide: ``gemm.Gemm.seg``)


def out_ring(nr: int) -> int:
    """The memtile address of the output rings of nr chunks a row."""
    return GATE - ROWS * nr * OCH


# memtile locks (per column). The A strip, per core row r: FULL r (its segments filled: a fill gives every row one, the
# row's first pass of the strip takes one per segment), FREE r (its segments read: the strip's segments at the start,
# ``seq.DitSeq.segments``; the row's last pass gives one per segment); the gate (MM2S 5 looped back to S2MM 5, one word
# a BD) turns a segment's four FREEs into the fill's FILL_OK and its FILL_DONE into the four FULLs. Per core row r its
# outputs' (``seq.DitSeq.mode`` sets them): OE r (a ring's empty half chunks), OF r (full ones), RE r (an area's
# drained half chunks: a pass's residual fill takes them all), RF r (its residual filled). A norm GEMM's statistics
# object (``gemm.Gemm.issue``: past its A strip): SE (the rows' given back: a fill takes all four), SF (filled: each
# row's send takes one)
L_FULL, L_FREE, L_FILL_OK, L_FILL_DONE = 0, 4, 8, 9
L_OE, L_OF, L_RE, L_RF = 10, 14, 18, 22
L_SE, L_SF = 26, 27
MEM_LOCKS = {**{L_FULL + r: 0 for r in range(ROWS)}, L_FILL_OK: 0, L_FILL_DONE: 0, L_SE: ROWS, L_SF: 0}

# memtile BDs (even channels 0 - 23, odd 24 - 47): per channel a pinned BD or chain (the outputs': rewritten only where
# their memory changes, ``seq.DitSeq.mode``, so that a ring's producer and consumer keep their iteration positions
# together) and a pool its two directions share (``seq``); S2MM 5's static landing BD (``GATE_LAND``)
PINNED = {0: (0,), 2: (7,), 4: (14, 15, 16, 17), 1: (24,), 3: (31,)}  # (S2MM r's receive BD; MM2S 4's drain chain)
POOLS = {0: tuple(range(1, 7)), 2: tuple(range(8, 14)), 4: tuple(range(18, 24)), 1: tuple(range(25, 31)),
         3: tuple(range(32, 39)), 5: tuple(range(39, 47))}
GATE_LAND = 47


class DitDesign(ArtcOperator):
    """The static design. Its runtime sequence is a probe (never run: the transactions are built on the host) whose
    tasks make aiecc route the memtiles' task-complete tokens; ``check_endpoints`` checks the shim channels."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]] = {"D": (txn.MM2S, 0), "B": (txn.MM2S, 1), "O": (txn.S2MM, 0)}

    def __init__(self, *, win: str = "") -> None:
        """win: a region of the core program between event0 / event1 (counter windows: ``core.WINS``)."""
        super().__init__()
        self.win = win

    def get_kernel_src(self) -> str:
        return core.source(win=self.win)

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec(ArgDirection.IN, (4096,), bfloat16), ArgSpec(ArgDirection.OUT, (4096,), bfloat16)]

    def get_mlir_artifact(self):
        i32 = np.dtype[np.int32]

        def ty(n: int) -> type[np.ndarray]:
            return np.ndarray[(n // 4,), i32]
        bufs_l1 = (("ab", 0x8000), ("o0", OCH), ("o1", OCH), ("c", C_BYTES), ("ws", WS), ("rec", REC), ("ext", 16))
        k_main = Kernel(f"{core.P}_main", "kernel.o", [ty(n) for _, n in bufs_l1])
        mems = [Tile(c, 1) for c in range(COLS)]
        shims = [Tile(c, 0) for c in range(COLS)]
        cores = [[Tile(c, r + 2) for r in range(ROWS)] for c in range(COLS)]
        heap = [Buffer(type=ty(GATE), tile=mems[c], name=f"dit_heap_{c}", address=0) for c in range(COLS)]
        d_in = [Flow(shims[c], mems[c], src_channel=0, dst_channel=4, name=f"dit_din{c}") for c in range(COLS)]
        d_out = [Flow(mems[c], shims[c], src_channel=4, dst_channel=0, name=f"dit_dout{c}") for c in range(COLS)]
        b = [Flow(shims[B_SHIM[r]], [cores[c][r] for c in range(COLS)], src_channel=1, name=f"dit_b{r}")
             for r in range(ROWS)]
        a = {(c, r): Flow(mems[c], cores[c][r], src_channel=r, dst_channel=0, name=f"dit_a{c}_{r}")
             for c in range(COLS) for r in range(ROWS)}
        o = {(c, r): Flow(cores[c][r], mems[c], src_channel=0, dst_channel=r, name=f"dit_o{c}_{r}")
             for c in range(COLS) for r in range(ROWS)}
        gate = [Flow(mems[c], mems[c], src_channel=5, dst_channel=5, name=f"dit_gate{c}") for c in range(COLS)]
        loops = [paging.loop_flow(cores[c][r]) for c in range(COLS) for r in range(ROWS)]
        flows = d_in + d_out + b + list(a.values()) + list(o.values()) + gate + loops
        dmas, workers = [], []
        for c in range(COLS):  # (the gate's words land in a scratch word: a static chain, no locks)
            gs = Buffer(type=ty(64), tile=mems[c], name=f"dit_gs_{c}", address=GATE)
            dmas.append(TileDma(mems[c], [DmaChannel(DMAChannelDir.S2MM, 5, [Bd(gs, tap=TAP((16,), 0, [1], [1]),
                                                                                bd_id=GATE_LAND)])]))
        for c in range(COLS):
            for r in range(ROWS):
                t = cores[c][r]
                at = {"ab": L1["r2"], **{n: L1[n] for n, _ in bufs_l1[1:]}}
                bufs = {n: Buffer(type=ty(sz), tile=t, name=f"dit_{n}_{c}_{r}", address=at[n]) for n, sz in bufs_l1}
                ab = bufs["ab"]

                def part(off: int, n: int) -> TAP:  # (n bytes at byte off of the A / B regions)
                    return TAP((0x2000,), (off - L1["r2"]) // 4, [n // 4], [1])
                # (locks 6, 7: the attention's pair handover, ``core``: no BD takes them; 8 - 10 the pages')
                inits = (("af", 2), ("aa", 0), ("bf", 4), ("bb", 0), ("of", NO), ("oo", 0), ("rd", 0), ("dn", 0),
                         ("ps", 0), ("pd", 0), ("pw", 0))
                af, aa, bf, bb, of, oo, _, _, ps, pd, _ = (Lock(t, lock_id=i, init=v, name=f"dit_{n}_{c}_{r}")
                                                           for i, (n, v) in enumerate(inits))
                dmas.append(TileDma(t, [
                    DmaChannel(DMAChannelDir.S2MM, a[c, r].endpoint(t),
                               [Bd(ab, tap=part(AB[n], A_OBJ), acquires=[Acquire(af)], releases=[Release(aa)])
                                for n in ("a0", "a1")]),
                    DmaChannel(DMAChannelDir.S2MM, b[r].endpoint(t),
                               [Bd(ab, tap=part(AB[n] + h * Q // 2, Q // 2), acquires=[Acquire(bf)],
                                   releases=[Release(bb)]) for n in ("b0", "b1") for h in (0, 1)]),
                    DmaChannel(DMAChannelDir.MM2S, o[c, r].endpoint(t),
                               [Bd(bufs[n], tap=TAP((OCH // 4,), 0, [OCH // 4], [1]), acquires=[Acquire(oo)],
                                   releases=[Release(of)]) for n in ("o0", "o1")]),
                    DmaChannel(DMAChannelDir.MM2S, 1,  # (a page's B slots, held by the core: ``paging.loop_flow``)
                               [Bd(ab, tap=part(AB[n] + h * Q // 2, Q // 2), acquires=[Acquire(ps)],
                                   releases=[Release(pd)]) for n in ("b0", "b1") for h in (0, 1)]),
                ]))

                def core_fn(ab_, o0, o1, cb, w, rec, ext, km):
                    km(ab_, o0, o1, cb, w, rec, ext)
                workers.append(Worker(core_fn, [*(bufs[n] for n, _ in bufs_l1), k_main], tile=t, stack_size=STACK,
                                      while_true=False))
        ty_arg = np.ndarray[(4096,), np.dtype[bfloat16]]

        def seq(X, Y):  # (the probe: awaited tasks on the memtile channels the transactions await; never run)
            tasks = []
            for c in range(COLS):
                eps = [d_in[c].endpoint(mems[c]), d_out[c].endpoint(mems[c])] + \
                    [o[c, r].endpoint(mems[c]) for r in range(ROWS)] + [a[c, r].endpoint(mems[c]) for r in range(ROWS)]
                for ep in eps:
                    t = ep.task(Bd(heap[c], tap=TAP((GATE // 4,), 0, [256], [1])), wait=True)
                    t.start()
                    tasks.append(t)
                d_in[c].fill(X, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]))
                d_out[c].drain(Y, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]), wait=True)
            for r in range(ROWS):
                b[r].fill(X, tap=TAP((4096,), 0, [1, 1, 1, 512], [0, 0, 0, 1]))
            for t in tasks:
                t.await_()
                t.free()
        rt = Runtime(seq, [ty_arg, ty_arg])
        for f in flows:
            rt.add_flow(f)
        for d in dmas:
            rt.add_tile_dma(d)
        return Program(NPU2(), rt, workers=workers).resolve_program()

    def check_endpoints(self, insts: np.ndarray) -> None:
        """The probe's memtile token controllers are ``txn.MEM_CONTROLLER_ID`` (the transactions assume it)."""
        for name, f in txn.decode(insts):
            if name == "maskwrite32" and f["mask"] in (0x1F00, 0xFF00) and (f["addr"] >> 20) & 31 == 1:
                assert (f["value"] >> 8) & 0xFF == txn.MEM_CONTROLLER_ID, f

"""Control streams of the MoE prefill's work-list operators (``expert_gemm``, ``gather``, ``slot_rot``): a column's shim
streams control packets from DDR into its own TileControl (the decode's mechanism, ``decode.route``; the
``aie2p-coding`` skill's ``reference/dma.md``), here host-written per layer, so that one static operator runs any number
of chunks, each at data-dependent addresses.

A column's packet-switched MM2S channel carries its control blocks (stream id ``CID``, routed to the shim's TileControl:
``ROUTE``) between its data (id ``XID``; ``PAIR``: data for two columns). Block 0 is the runtime sequence's own fill of
the control argument: its BD stamps the first stream header (the block's words begin with its first packet's control
header) and the sequence's fills move whole objects of the channel's ObjectFifo (block 0 padded by idempotent
rewrites, ``padding``). Block 0 starts block 1; block k >= 1 writes the BDs of its tasks (whole: two packets each,
``bd_packets``; or their address words), pushes them, then writes block k + 1's BD (no packet header: its words carry
their stream headers) and pushes it. The channel's FIFO order makes block k + 1 run after the tasks block k queued on it.

BD words from a 4-dimensional tap [iteration, d2, d1, d0] (bf16 units, d0 contiguous: ``bd_words``), as the runtime
sequence's BDs encode them (``txn.Txn.shim_bd``). A layer's streams, thousands of blocks, are written in C++
(``_native.moe_*_streams``, ``ctl_stream``) from what is the same in all of them: each operator's block bodies
(``template``), its block 0 and the packets that start the next block (``blocks``)."""


import numpy as np

from .. import _native, txn
from ..decode.route import CTL_ARB, CTL_MSEL
from ..gemm.weight_stream import STREAM_IDS
from ..iron.taplib import TensorAccessPattern
from ..npu_regs import SHIM_TILE
from ..operators.fused.ctrlpkt import parity, slot

CID = 9  # stream ids: control packets (as the decode overlay's: ``decode.route``)
XID, XID2 = STREAM_IDS  # the channel's data: a GEMM's weights, its second stream's (``expert_gemm``)
PAIR, PAIR2 = 4, 5  # the same for the channel's column and the next one
# the control route on a shim's MM2S1 (stream-switch slave South 7; the configuration's: slots 0 and 1, the data's ids ->
# arbiters from 0 up, msels from 0 up -> North, East; its control-packet overlay: arbiter 5): slot 2 (CID) -> the decode
# route's arbiter and msel -> master Tile_Ctrl, packet mode, the header kept (AM029 PL_MODULE Stream_Switch_*)
SW_SOUTH7, SW_MASTER_TILE_CTRL = 0x3F290, SHIM_TILE.tile_ctrl_master
ROUTE = ((SW_SOUTH7 + 8, slot(CID, CTL_ARB) | CTL_MSEL << 4),
         (SW_MASTER_TILE_CTRL, 1 << 31 | 1 << 30 | 1 << (3 + CTL_MSEL) | CTL_ARB))
NEXT_WORDS = 15  # (a block's tail: the next block's BD, whole, and its push)
WORD_S = 0.717e-9  # (s a word of control packets takes on its way into the TileControl)
CHANNEL = 1  # the packet-switched MM2S channel (the control route's: MM2S1)


def ctl(addr: int, data: list[int]) -> list[int]:
    """One control packet: stream header, control header (a write of 1-4 words at the shim's register addr), data."""
    assert 1 <= len(data) <= 4
    return [parity(CID), parity(((len(data) - 1) << 20) | (addr & 0xFFFFF)), *data]


def bd_packets(bd: int, words: list[int]) -> list[int]:
    """The two packets that write shim BD ``bd`` whole."""
    assert 0 <= bd < txn.SHIM_BDS and len(words) == 8
    reg = txn.SHIM_BD0 + txn.BD_BYTES * bd
    return ctl(reg, words[:4]) + ctl(reg + 16, words[4:])


def push(direction: int, channel: int, bd: int, *, repeat: int = 1, token: bool = False) -> list[int]:
    """The packet that queues BD ``bd`` on a channel of the shim."""
    assert 1 <= repeat <= 256
    return ctl(txn.QUEUE[direction][channel], [int(token) << 31 | (repeat - 1) << 16 | bd])


def padding(reg: int, words: list[int], n: int) -> list[int]:
    """n words of control packets (3 .. 6 words each) rewriting ``words`` (at least 4) at reg: idempotent."""
    q, r = divmod(n, 6)
    sizes = [6] * q if r == 0 else [6] * q + [r] if r >= 3 else [6] * (q - 1) + [4, 2 + r]  # (r 1, 2: 4 + 3, 4 + 4)
    assert sum(sizes) == n and all(3 <= s <= 6 for s in sizes), n
    out: list[int] = []
    for s in sizes:
        out += ctl(reg, words[:s - 2])
    return out


def bd_words(address: int, tap: TensorAccessPattern, *, packet: int | None = None, next_bd: int | None = None,
             acquire: tuple[int, int] | None = None, release: tuple[int, int] | None = None) -> list[int]:
    """A shim BD's 8 words for ``tap`` (sizes [iteration, d2, d1, d0], strides [step, s2, s1, 1] in bf16 units) of the
    buffer at device address ``address``: the transfer d2 x d1 x d0 from address + 2 offset, repeated by its task with
    the address advancing ``step`` per execution (Iteration_Wrap = the iteration size). packet / next_bd / acquire /
    release: as ``txn.Txn.shim_bd``."""
    (it, d2, d1, d0), (s_it, s2, s1, s0) = tap.sizes, tap.strides
    assert s0 == 1 and d0 % 2 == 0 and (d1 == 1 or s1 % 2 == 0) and (d2 == 1 or s2 % 2 == 0), (tap.sizes, tap.strides)
    nbytes = 2 * d2 * d1 * d0
    w = txn.bd_words(address + 2 * tap.offset, nbytes)
    dims = [0, 0, 0]
    if d1 > 1 or d2 > 1:
        n0, n1 = d0 // 2, d1
        stride1 = s1 // 2 if d1 > 1 else n0
        stride2 = s2 // 2 if d2 > 1 else n0 * n1
        assert 0 < n0 < 1024 and 0 < n1 < 1024 and 0 < stride1 <= 1 << 20 and 0 < stride2 <= 1 << 20, tap
        dims = [n0 << 20, (n1 << 20) | (stride1 - 1), stride2 - 1]
    iteration = 0
    if it > 1:
        assert s_it > 0 and s_it % 2 == 0 and s_it // 2 <= 1 << 20 and it <= 64, tap
        iteration = ((it - 1) << 20) | (s_it // 2 - 1)
    if packet is not None:
        w[2] |= txn.bd_packet_bits(packet)
    w7 = txn.BD_VALID | (0 if next_bd is None else next_bd << 27 | txn.BD_USE_NEXT) | txn.shim_lock_bits(acquire, release)
    return [*w, dims[0], txn.BD_BURST_512B | dims[1], txn.BD_AXCACHE | dims[2], iteration, w7]


# ----------------------------------------------------------------------
# Streams
# ----------------------------------------------------------------------

Template = tuple[np.ndarray, np.ndarray]  # (a block body's words: uint32; its address slots (S, 4) int64)


def template(words: list[int] | np.ndarray, slots: list[tuple[int, int, int, int]]) -> Template:
    """A block body with slots (lo word, hi word, base index, offset): the value bases[base index] + offset goes into
    word lo (low 32 bits) and word hi (ORed: its high bits; an address), or, hi -1, into word lo alone; the slots'
    words zero here."""
    w = np.array(words, np.uint32)
    for lo, hi, _, _ in slots:
        w[lo] = 0
        if hi >= 0:
            w[hi] &= 0xFFFF0000
    return w, np.array(slots, np.int64).reshape(-1, 4)


def blocks(bodies: list[Template], *, b0_words: int, bds: tuple[int, int],
           wait_bd: int | None = None) -> _native.CtlBlocks:
    """What an operator's streams consist of: block 0 (b0_words, its first stream header the fill's; it starts the first
    block in BD bds[1]), the blocks' ``bodies``, and the two tails that start the next one, in bds[0] and bds[1] in turn
    (the BD whole, its length, address and lock bits zero: the stream's own). ``wait_bd``: block 0 can also queue, before
    the first block, a wait of any length: block 0's padding streamed again as often as the stream asks (``wait_words``,
    ``WORD_S`` each), rewriting that BD, its own, as it is."""
    own = (0, 1, 2, 7)  # (the BD's words that differ: ``_native.CtlBlocks``' fields 0 .. 3)
    bd = [0, 0, 0, 0, txn.BD_BURST_512B, txn.BD_AXCACHE, 0, txn.BD_VALID]

    def start(i: int) -> list[int]:
        return bd_packets(bds[i], bd) + push(txn.MM2S, CHANNEL, bds[i])

    first, wait = push(txn.MM2S, CHANNEL, bds[1]), None
    n = wait_words(b0_words)
    if wait_bd is not None:
        head = 2 * 2 * len(ctl(0, [0] * 4))  # (the two BDs' packets)
        wait = (head - 1, head + n, *ctl(txn.SHIM_BD0 + txn.BD_BYTES * wait_bd, [n])[1:])

    def block0(w: list[int], at: tuple[int, int] = (0, 0)) -> np.ndarray:
        if wait_bd is None:
            pad = padding(txn.SHIM_BD0 + txn.BD_BYTES * bds[1], w, b0_words + 1 - NEXT_WORDS)
            return np.array((bd_packets(bds[1], w) + pad + first)[1:], np.uint32)
        d = [n, *at, *bd[3:]]
        pad = padding(txn.SHIM_BD0 + txn.BD_BYTES * wait_bd, d, n)
        words = bd_packets(bds[1], w) + bd_packets(wait_bd, d) + pad + push(txn.MM2S, CHANNEL, wait_bd) + first
        return np.array(words[1:], np.uint32)

    b0 = block0(bd)
    fields = [(int(i), f) for f, q in enumerate(own)
              for i in np.flatnonzero(block0([x ^ (k == q) for k, x in enumerate(bd)]) != b0)]
    if wait_bd is not None:
        fields += [(int(i), 4 + f) for f in (0, 1) for i in np.flatnonzero(block0(bd, (f == 0, f == 1)) != b0)]
    return _native.CtlBlocks(b0, fields, bodies, np.array(start(0) + start(1), np.uint32), wait)


def wait_words(b0_words: int) -> int:
    """The words of a wait of block 0 (``blocks``): its padding."""
    return b0_words + 1 - 2 * NEXT_WORDS


def acquire(locks: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The acquire bits (uint32) of blocks that take ``values`` of the shim's ``locks`` (``txn.shim_lock_bits``'; a
    value of 0: none), for ``_native.ctl_stream``."""
    lk, v = np.asarray(locks, np.int64), np.asarray(values, np.int64)
    return np.where(v > 0, 1 << 12 | ((-v) & 0x7F) << 5 | lk, 0).astype(np.uint32)

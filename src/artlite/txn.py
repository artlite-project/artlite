"""NPU transactions (the ``insts.bin`` format) built on the host.

aiecc lowers an operator's runtime sequence to a transaction: a list of register
writes and waits that the NPU firmware executes for one dispatch. A design whose
cores interpret their inputs (the Gemma decode overlay) is sequenced at run time
instead: the host writes the transaction of every dispatch itself - which shim DMA
reads and writes to issue, in which order, how long - so one compiled design runs
any number of phases, tokens or variants without a recompile or a second hardware
context.

:class:`Txn` encodes the operations (word layout: mlir-aie ``aie/Runtime/TxnEncoding.h``).
The shim DMA helpers write a buffer descriptor with the final device address (no
firmware address patch) and push it on a channel's task queue; ``sync`` waits for
the task-complete tokens of channels whose tasks were pushed with ``token=True``.

Rules of the shim DMA (AM029, NOC module):
- 16 BDs per shim tile, shared by its 2 MM2S (DDR -> array) and 2 S2MM channels; a
  BD may be rewritten once the task that used it is complete;
- a channel queues at most 4 tasks (a push on a full queue blocks the firmware);
- a BD's AxQoS field must stay 0 (1 and 15 hang the NPU until a reboot, 8 changes nothing);
- a BD may walk DDR in three dimensions (``dims``): gathering a stream from strips
  of several buffers (MM2S) or scattering one over them (S2MM).

Memory-tile DMA (AM029 MEMORY_TILE_MODULE; the words aiecc writes for its runtime tasks):
- 48 BDs of 8 words at 0xA0000 + 32 bd, by channel parity (even channels BDs 0-23, odd 24-47; a next-BD id is
  absolute); 6 S2MM and 6 MM2S channels, control at 0xA0600 + 8 c (S2MM) / 0xA0630 + 8 c (MM2S), the start queue at
  + 4 (``mem_push``: BD | (repeat - 1) << 16 | token << 31);
- a BD's base is a word address in the tile's 1.5 MB view: the west neighbour's memory from 0, the tile's own from
  ``MEM_OWN``, the east neighbour's from ``MEM_EAST`` (channels 0-3 only); lock ids likewise: west 0-63, own 64-127,
  east 128-191 (``mem_lock``); 4 dimensions (d0..d2 with wraps, d3 a stride) and an iteration;
- a BD's lock acquire is "greater or equal" (subtracting the value) or "equal"; a release needs no acquire (aiecc's
  verifier wants both or neither; the hardware does not);
- an S2MM channel ignores TLAST by default: a BD's length decides, whatever the sender's BD sizes;
- every memory tile's task-complete tokens go to controller ``MEM_CONTROLLER_ID`` (as aiecc routes them).
"""

from array import array
from collections.abc import Mapping

import numpy as np

from . import settings
from .npu_regs import CORE_TILE, MEM_TILE

DDR_AIE_ADDR_OFFSET = 0x80000000  # device address of a host buffer = its paddr + this

# opcodes
OP_WRITE, OP_BLOCKWRITE, OP_MASKWRITE, OP_MASKPOLL, OP_TCT, OP_DDR_PATCH = 0, 1, 3, 4, 0x80, 0x81
OP_NOOP, OP_LOAD_PDI, OP_CREATE_SCRATCHPAD = 5, 8, 10  # (a PDI load's id: word 0 bits 31:16, not in words 1 .. 3)
# a register (pair) updated from a scratchpad parameter: word 0 bits 15:8 the parameter's slot, 23:16 the function
# (UPDATE_INCR: the value added), word 2 the register's address
OP_UPDATE, UPDATE_INCR = 12, 1
# words of the fixed-size operations (a blockwrite and the custom operations, 0x80 on, carry their byte size)
_OP_WORDS = {OP_WRITE: 6, OP_MASKWRITE: 7, OP_MASKPOLL: 7, OP_NOOP: 1, 6: 1, 7: 7, OP_LOAD_PDI: 4,
             OP_CREATE_SCRATCHPAD: 4, OP_UPDATE: 3}
_OP_NAMES = {OP_WRITE: "write32", OP_BLOCKWRITE: "blockwrite", OP_MASKWRITE: "maskwrite32", OP_MASKPOLL: "maskpoll32",
             OP_TCT: "sync", OP_DDR_PATCH: "patch", OP_NOOP: "noop", OP_LOAD_PDI: "load_pdi",
             OP_CREATE_SCRATCHPAD: "create_scratchpad", OP_UPDATE: "update_from_scratchpad"}

# shim tile DMA registers (row 0)
SHIM_BD0 = 0x1D000
BD_BYTES = 0x20
S2MM, MM2S = 0, 1  # directions (the sync operation's encoding)
CTRL = {S2MM: (0x1D200, 0x1D208), MM2S: (0x1D210, 0x1D218)}
QUEUE = {S2MM: (0x1D204, 0x1D20C), MM2S: (0x1D214, 0x1D21C)}
# a channel's status: Task_Queue_Size (bits 22:20) counts the tasks queued behind the one it runs, Channel_Running (bit
# 19) is set while it runs one (aie-rt's pending count: the size, plus 1 while running)
QUEUE_STATUS = {S2MM: (0x1D220, 0x1D224), MM2S: (0x1D228, 0x1D22C)}
SHIM_LOCK0 = 0x14000  # shim lock n's value at SHIM_LOCK0 + 16 n (16 locks)
SHIM_BDS = 16
QUEUE_DEPTH = 4  # tasks a channel queues (behind the one it runs)
PART_ALIGN = 16  # (words: a transaction's later parts start on a 64-byte line, ``Txn.cut``)
QUEUE_POLL = (0x780000, 0x700000, 0x600000)  # (status bits a poll waits to read as zero so that all but the newest
# k = 0, 1, 2 tasks pushed are complete: not running and none queued, none queued, at most one queued)
CONTROLLER_ID = 15  # the firmware's task-complete-token controller (as aiecc sets it)

# memory tile (row 1; its registers: ``npu_regs.MEM_TILE``)
MEM_BD0, MEM_S2MM_CTRL, MEM_MM2S_CTRL, MEM_LOCK0 = (MEM_TILE.bds[0], MEM_TILE.dma[0], MEM_TILE.mm2s_ctrl,
                                                    MEM_TILE.locks[0])
MEM_WEST, MEM_OWN, MEM_EAST = 0, 0x20000, 0x40000  # word-address bases of the three memories a BD can reach
MEM_BDS, MEM_CONTROLLER_ID = 48, 26
MEM_ITER_CURRENT = 23  # a memory-tile BD's word 6: Iteration_Current's bits from here (28:23; the DMA advances it at
# each load of the BD, a write sets it)
CORE_LOCK0 = CORE_TILE.locks[0]  # a core tile's lock values (16 B apart)

# shim BD words 3 .. 7 that no dimension, iteration or lock changes (words 0 .. 2: length, address, packet header)
BD_BURST_512B = 3 << 30  # word 4: AXI burst length 32 beats
BD_AXCACHE = 2 << 24  # word 5 (its AxQoS field, bits 23:20, is never nonzero: ``BD_QOS_MASK``)
BD_QOS_MASK = 0xF << 20
BD_VALID = 1 << 25  # word 7
BD_USE_NEXT = 1 << 26  # word 7: the task continues with BD Next_BD (bits 30:27)
BD_PACKET = 1 << 30  # word 2: Enable_Packet; Packet_ID is bits 23:19 (``bd_packet_bits``)
PACKET_IDS = 32

NO_OP_INDEX = 0xFFFFFFFF  # the firmware's ``txn_op_idx`` when it reports no operation (ert.h)


class HardwareLimitError(ValueError):
    """A transaction field or id the hardware cannot encode, or a transaction that breaks a rule of the shim DMA
    (``verify``); the message names the offending values."""


def tile_address(col: int, row: int, reg: int) -> int:
    """Absolute address of a tile register (NPU2: column << 25 | row << 20 | offset)."""
    return (col << 25) | (row << 20) | reg


def address_row(addr: int) -> int:
    """The tile row of an absolute address (``tile_address``)."""
    return (addr >> 20) & 0x1F


class Txn:
    """A transaction under construction; ``words()`` returns it with its header. Its operations' words lie in one flat
    array: a list per operation, flattened into the words at the end, made Qwen4's load build its 496 decode steps in
    150 s instead of 53."""

    def __init__(self):
        # (the header: device generation 4, 6 rows, 8 columns, 1 memory-tile row)
        self._header = ((6 << 24) | (4 << 16) | (1 << 8), (1 << 8) | 8)
        self._body = array("I")  # (the operations' words)
        self._starts = array("q")  # (each operation's first word in ``_body``)
        self.addrs: list[tuple[int, int]] = []  # (the word index of each shim BD's address low word, the address)
        self._cuts: list[tuple[int, int, int]] = []  # (``cut``: per later part the operations before it, the previous
        # part's end word, its header's word)

    @property
    def n_ops(self) -> int:
        """Operations so far."""
        return len(self._starts)

    @property
    def n_words(self) -> int:
        """Words so far, with the header."""
        return 4 + len(self._body)

    def _add(self, words: list[int]) -> int:
        """Append an operation; returns its word index in ``words()``."""
        at = 4 + len(self._body)
        self._starts.append(at - 4)
        self._body.extend(words)
        return at

    def write32(self, addr: int, value: int) -> int:
        return self._add([OP_WRITE, 0, addr, 0, value, 24])

    def maskwrite32(self, addr: int, value: int, mask: int) -> int:
        return self._add([OP_MASKWRITE, 0, addr, 0, value, mask, 28])

    def blockwrite(self, addr: int, data: list[int]) -> int:
        return self._add([OP_BLOCKWRITE, 0, addr, 4 * (4 + len(data)), *data])

    def maskpoll32(self, addr: int, value: int, mask: int) -> int:
        """Wait until the register's bits ``mask`` hold ``value``."""
        return self._add([OP_MASKPOLL, 0, addr, 0, value, mask, 28])

    def sync(self, *, col: int, direction: int, channel: int, ncol: int = 1, row: int = 0) -> None:
        """Wait for the task-complete tokens of ``channel`` (``direction`` S2MM / MM2S) of the
        tiles of row ``row`` in columns col .. col + ncol - 1."""
        self._add([OP_TCT, 16, direction | (row << 8) | (col << 16), (1 << 8) | (ncol << 16) | (channel << 24)])

    # ------------------------------------------------------------------
    # Shim DMA
    # ------------------------------------------------------------------

    def token_controller(self, col: int, direction: int, channel: int) -> None:
        """Route the channel's task-complete tokens to the firmware (once per channel and
        dispatch, before its first task with a token)."""
        self.maskwrite32(tile_address(col, 0, CTRL[direction][channel]), CONTROLLER_ID << 8, 0x1F00)

    def shim_bd(self, col: int, bd: int, *, address: int, nbytes: int,
                dims: tuple[int, int, int, int] | None = None, iteration: tuple[int, int] | None = None,
                next_bd: int | None = None, packet: int | None = None, acquire: tuple[int, int] | None = None,
                release: tuple[int, int] | None = None) -> int:
        """Write shim BD ``bd`` of column ``col``: ``nbytes`` bytes from the device address
        ``address`` (``device_address`` of a host buffer) on, contiguous - or, with ``dims`` = (n0,
        n1, s1, s2) in 32-bit words, word number i0 + n0 * (i1 + n1 * i2) of the stream at address
        + 4 * (i0 + i1 * s1 + i2 * s2) (i0 < n0, i1 < n1): strips of n0 words, n1 of them s1
        apart, such groups s2 apart. ``iteration`` = (step, count) in 32-bit words: execution i of a task
        that repeats the BD (``shim_push(repeat=)``) starts at address + 4 * step * (i % count). Returns the
        word index of the BD in ``words()``: [length in words, address low, address high] may be rewritten
        there (``bd_words``) before a later dispatch of the same transaction. next_bd: the task continues with that BD
        (a chain: one queue entry). packet: the MM2S stream gets a packet header of this id (a packet-switched
        channel); acquire (lock, value): the BD waits for shim lock ``lock`` >= value and subtracts it; release (lock,
        value): adds value to it when done."""
        if not 0 <= bd < SHIM_BDS:
            raise HardwareLimitError(f"shim BD id {bd}: 0 .. {SHIM_BDS - 1}")
        d0 = d1 = d2 = 0
        if dims is not None:
            n0, n1, s1, s2 = dims
            if not (0 < n0 < 1024 and 0 < n1 < 1024 and 0 < s1 <= 1 << 20 and 0 < s2 <= 1 << 20):
                raise HardwareLimitError(f"shim BD dims (n0, n1, s1, s2) = {dims}: sizes 1 .. 1023, "
                                         f"strides 1 .. 2^20 words")
            if nbytes % (4 * n0 * n1):
                raise HardwareLimitError(f"shim BD of {nbytes} bytes is not a whole number of dims {dims} groups")
            d0, d1, d2 = n0 << 20, (n1 << 20) | (s1 - 1), s2 - 1  # (size, step - 1); d0 steps by single words
        it = 0
        if iteration is not None:  # BD word 6: Iteration_Current 0, Iteration_Wrap - 1, Iteration_Stepsize - 1
            step, count = iteration
            if not (0 < step <= 1 << 20 and 0 < count <= 64):
                raise HardwareLimitError(f"shim BD iteration (step, count) = {iteration}: step 1 .. 2^20 words, "
                                         f"count 1 .. 64")
            it = ((count - 1) << 20) | (step - 1)
        nxt = 0
        if next_bd is not None:  # (BD word 7: Next_BD, Use_Next_BD)
            if not 0 <= next_bd < SHIM_BDS:
                raise HardwareLimitError(f"shim BD {bd}: next BD id {next_bd}: 0 .. {SHIM_BDS - 1}")
            nxt = next_bd << 27 | BD_USE_NEXT
        w = bd_words(address, nbytes)
        if packet is not None:
            w[2] |= bd_packet_bits(packet)
        nxt |= shim_lock_bits(acquire, release)
        at = self.blockwrite(tile_address(col, 0, SHIM_BD0 + BD_BYTES * bd),
                             [*w, d0, BD_BURST_512B | d1, BD_AXCACHE | d2, it, BD_VALID | nxt]) + 4
        self.addrs.append((at + 1, address))
        return at

    def shim_push(self, col: int, direction: int, channel: int, bd: int, *, token: bool = False,
                  repeat: int = 1) -> None:
        """Queue BD ``bd`` as a task of the channel (``token``: a task-complete token for ``sync``)."""
        if not 1 <= repeat <= 256:
            raise HardwareLimitError(f"shim task repeat {repeat}: 1 .. 256")
        self.write32(tile_address(col, 0, QUEUE[direction][channel]), (int(token) << 31) | ((repeat - 1) << 16) | bd)

    def set_token(self, op: int) -> None:
        """Give the queue push of operation number ``op`` (a ``shim_push``) a task-complete token."""
        i = self._starts[op]
        if self._body[i] != OP_WRITE:
            raise ValueError(f"operation {op} is not a queue push: {self._body[i:i + 6].tolist()}")
        self._body[i + 4] |= 1 << 31

    def shim_task(self, col: int, direction: int, channel: int, bd: int, *, address: int, nbytes: int,
                  token: bool = False) -> int:
        """BD + push: read (MM2S) or write (S2MM) ``nbytes`` contiguous bytes at ``address`` through the channel
        once. Returns the BD's word index (see ``shim_bd``)."""
        at = self.shim_bd(col, bd, address=address, nbytes=nbytes)
        self.shim_push(col, direction, channel, bd, token=token)
        return at

    # ------------------------------------------------------------------
    # Memory tile DMA, locks
    # ------------------------------------------------------------------

    def mem_bd(self, col: int, bd: int, words: list[int]) -> int:
        """Write memory-tile BD ``bd`` of column ``col`` (``mem_bd_words``)."""
        if not 0 <= bd < MEM_BDS:
            raise HardwareLimitError(f"memory-tile BD id {bd}: 0 .. {MEM_BDS - 1}")
        return self.blockwrite(tile_address(col, 1, MEM_BD0 + 32 * bd), words)

    def mem_push(self, col: int, direction: int, channel: int, bd: int, *, repeat: int = 1, token: bool = False) -> int:
        """Queue memory-tile BD ``bd`` as a task of the channel (``repeat`` runs); returns the operation's number (for
        ``set_token``)."""
        if not (1 <= repeat <= 256 and 0 <= bd < MEM_BDS and 0 <= channel < 6 and bd // 24 == channel % 2):
            raise HardwareLimitError(f"memory-tile task: BD {bd} (0 .. {MEM_BDS - 1}, by channel parity: even channels "
                                     f"0 .. 23, odd 24 .. 47) on channel {channel} (0 .. 5), repeat {repeat} "
                                     f"(1 .. 256)")
        reg = (MEM_S2MM_CTRL if direction == S2MM else MEM_MM2S_CTRL) + 8 * channel + 4
        n = self.n_ops
        self.write32(tile_address(col, 1, reg), (int(token) << 31) | ((repeat - 1) << 16) | bd)
        return n

    def mem_token_controller(self, col: int, direction: int, channel: int) -> None:
        """Route a memory-tile channel's task-complete tokens to the firmware (once per channel and dispatch)."""
        reg = (MEM_S2MM_CTRL if direction == S2MM else MEM_MM2S_CTRL) + 8 * channel
        self.maskwrite32(tile_address(col, 1, reg), MEM_CONTROLLER_ID << 8, 0xFF00)

    def lock_set(self, col: int, row: int, lock: int, value: int) -> None:
        """Set a lock's value (row 1: a memory tile's lock 0-63; rows 2-5: a core tile's 0-15)."""
        self.write32(tile_address(col, row, (MEM_LOCK0 if row == 1 else CORE_LOCK0) + 16 * lock), value)

    def take(self, op: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Remove the operations from number ``op`` on (none of an earlier part: ``cut``) and return them for ``put``:
        their words, each one's first word, their shim BDs' address low words (indices in those words) and addresses."""
        at = self._starts[op] if op < self.n_ops else len(self._body)
        words, starts = np.array(self._body[at:], np.uint32), np.array(self._starts[op:], np.int64) - at
        k = next((k for k in range(len(self.addrs), 0, -1) if self.addrs[k - 1][0] < at + 4), 0)
        addrs = np.array(self.addrs[k:], np.int64).reshape(-1, 2)
        del self._body[at:], self._starts[op:], self.addrs[k:]
        return words, starts, addrs[:, 0] - at - 4, addrs[:, 1]

    def put(self, words: np.ndarray, starts: np.ndarray, addr_at: np.ndarray, addresses: np.ndarray) -> None:
        """Append operations as ``take`` returns them (their address words written)."""
        at = len(self._body)
        self._body.frombytes(words.tobytes())
        self._starts.frombytes((starts + at).tobytes())
        self.addrs.extend(zip((addr_at + at + 4).tolist(), addresses.tolist(), strict=True))

    def cut(self) -> None:
        """End a part: the operations so far form one transaction, those added next another, with its own header
        ``PART_ALIGN`` words aligned behind it (``parts``); a dispatch of each part from the one buffer runs them in
        turn. Nothing may be queued across the cut (a part ends as a transaction does: ``overlay.Sequence.cut``)."""
        end = self.n_words
        start = -(-end // PART_ALIGN) * PART_ALIGN
        self._body.extend([0] * (start - end + 4))
        self._cuts.append((self.n_ops, end, start))

    def words(self) -> np.ndarray:
        """The transaction with its header; of one cut into parts (``cut``), each part with its header at its index
        (zeros between the parts)."""
        out = np.concatenate([np.zeros(4, np.uint32), np.frombuffer(self._body, np.uint32)])
        heads = [(0, 0), *((at, n) for n, _, at in self._cuts)]  # (header word, first operation)
        ends = [*(e for _, e, _ in self._cuts), self.n_words]
        nxt = [*(n for n, _, _ in self._cuts), self.n_ops]
        for (at, op0), end, op1 in zip(heads, ends, nxt, strict=True):
            out[at:at + 4] = [*self._header, op1 - op0, 4 * (end - at)]
        return out


def mem_lock(lock: int, base: int = MEM_OWN) -> int:
    """Memory-tile lock ``lock`` (0-63) of the tile ``base`` names (``MEM_WEST`` / ``MEM_OWN`` / ``MEM_EAST``) as its
    BDs number it."""
    if not 0 <= lock < 64:
        raise HardwareLimitError(f"memory-tile lock id {lock}: 0 .. 63")
    return lock + {MEM_WEST: 0, MEM_OWN: 64, MEM_EAST: 128}[base]


def _s7(v: int) -> int:
    if not -64 <= v < 64:
        raise HardwareLimitError(f"lock value {v}: -64 .. 63")
    return v & 0x7F


def mem_bd_words(*, addr: int, nwords: int, dims: list[tuple[int, int]] | None = None, base: int = MEM_OWN,
                 iteration: tuple[int, int] | None = None, acquire: tuple[int, int, bool] | None = None,
                 release: tuple[int, int] | None = None, next_bd: int | None = None) -> list[int]:
    """A memory-tile BD's 8 words: ``nwords`` 32-bit words from byte ``addr`` of the memory ``base`` names; ``dims``
    innermost first as (size, stride) in words, d0..d2 with sizes (< 1024) and an optional (0, stride) d3; iteration
    (step words, count <= 64): execution i of the BD since it was written starts at step * (i % count) (the count
    persists across tasks); acquire (lock, value,
    greater or equal: else equal), release (lock, value); next_bd: chain (the task runs it after this one)."""
    if not (addr % 4 == 0 and 0 <= addr < 1 << 19 and 0 < nwords < 1 << 17):
        raise HardwareLimitError(f"memory-tile BD: address {addr} (a word multiple below 2^19), {nwords} words "
                                 f"(1 .. 2^17 - 1)")
    w = [nwords, base + addr // 4, 0, 0, 0, 0, 0, 0]
    if next_bd is not None:
        if not 0 <= next_bd < MEM_BDS:
            raise HardwareLimitError(f"memory-tile BD next id {next_bd}: 0 .. {MEM_BDS - 1}")
        w[1] |= 1 << 19 | next_bd << 20
    for i, (size, stride) in enumerate(dims or []):
        if not 0 < stride <= 1 << 17:
            raise HardwareLimitError(f"memory-tile BD dimension {i}: stride {stride}: 1 .. 2^17 words")
        if i < 3:
            if not 0 < size < 1024:
                raise HardwareLimitError(f"memory-tile BD dimension {i}: size {size}: 1 .. 1023")
            w[2 + i] = (size << 17) | (stride - 1)
        else:
            if i != 3 or size != 0:
                raise HardwareLimitError(f"memory-tile BD dims {dims}: at most 4, the fourth (0, stride)")
            w[5] = stride - 1
    if iteration is not None and iteration[1] > 1:  # (an iteration of one step: none)
        step, count = iteration
        if not (0 < step <= 1 << 17 and count <= 64):
            raise HardwareLimitError(f"memory-tile BD iteration (step, count) = {iteration}: step 1 .. 2^17 words, "
                                 f"count <= 64")
        w[6] = ((count - 1) << 17) | (step - 1)
    w7 = 1 << 31
    if acquire is not None:
        lk, v, ge = acquire
        w7 |= lk | _s7(-v if ge else v) << 8 | 1 << 15
    if release is not None:
        lk, v = release
        w7 |= lk << 16 | _s7(v) << 24
    w[7] = w7
    return w


def shim_lock_bits(acquire: tuple[int, int] | None = None, release: tuple[int, int] | None = None) -> int:
    """A shim BD's word 7 lock fields: acquire (lock, value): wait for >= value, subtract it (Lock_Acq_Enable,
    Lock_Acq_Value = -value); release (lock, value): add value when done (Lock_Rel_Value, Lock_Rel_ID)."""
    w = 0
    if acquire is not None:
        lk, v = acquire
        if not (0 <= lk < 16 and 0 < v < 64):
            raise HardwareLimitError(f"shim BD acquire (lock, value) = {acquire}: lock 0 .. 15, value 1 .. 63")
        w |= 1 << 12 | ((-v) & 0x7F) << 5 | lk
    if release is not None:
        lk, v = release
        if not (0 <= lk < 16 and 0 < v < 64):
            raise HardwareLimitError(f"shim BD release (lock, value) = {release}: lock 0 .. 15, value 1 .. 63")
        w |= (v & 0x7F) << 18 | lk << 13
    return w


def bd_words(address: int, nbytes: int) -> list[int]:
    """The first three words of a shim BD: length in 32-bit words, address low, address high."""
    if not (nbytes % 4 == 0 and nbytes > 0 and address % 4 == 0 and 0 <= address < 1 << 48 and nbytes // 4 < 1 << 32):
        raise HardwareLimitError(f"shim BD of {nbytes} bytes at {address:#x}: a word multiple of 4 .. 16 GB at a "
                                 f"word-aligned address below 2^48")
    return [nbytes // 4, address & 0xFFFFFFFF, address >> 32]


def bd_packet_bits(packet: int) -> int:
    """A shim BD's word 2 packet fields (Enable_Packet, Packet_ID): its MM2S stream gets a header of this id."""
    if not 0 <= packet < PACKET_IDS:
        raise HardwareLimitError(f"packet id {packet}: 0 .. {PACKET_IDS - 1}")
    return BD_PACKET | packet << 19


def device_address(buffer: object, offset: int = 0, context: object = None) -> int:
    """The address the shim DMA uses for byte ``offset`` of a host buffer (an ``artlite``
    Buffer or Tensor) in the hardware context ``context`` (on XRT an instruction buffer has a separate
    address in each context: ``backend``; None: any context of the process)."""
    raw = getattr(buffer, "_raw", buffer)
    return (raw.paddr if context is None else raw.paddr_in(context)) + offset + DDR_AIE_ADDR_OFFSET


def without_ddr_patches(words: np.ndarray) -> np.ndarray:
    """A transaction (header included) with each DDR patch replaced by no-ops of its size, so that its BDs keep the
    addresses the host resolved. The firmware applies a patch with the command's buffer of its argument index: on
    XRT a full ELF's control program runs as a transaction whose command lists other buffers than the runtime
    sequence's arguments. Offsets and the byte size stay; the operation count grows."""
    out = np.array(words, np.uint32)
    body = out[4:]
    extra = 0
    for p, op in op_offsets(body):
        if op == OP_DDR_PATCH:
            n = int(body[p + 1]) // 4
            body[p:p + n] = OP_NOOP
            extra += n - 1
    out[2] += extra
    return out


def op_offsets(body: np.ndarray) -> list[tuple[int, int]]:
    """(word offset, opcode) of each operation of a transaction body (its words after the header; of a transaction in
    parts, one part's: ``op_words``); the one parser of the operations' lengths (``decode``, ``verify`` and the
    control-program tools walk it). A ValueError names an unknown opcode, an operation of length 0 or a body that ends
    inside an operation."""
    m = memoryview(np.ascontiguousarray(body, np.uint32)).cast("B").cast("I")
    out, p = [], 0
    while p < len(m):
        op = m[p] & 0xFF
        out.append((p, op))
        if op == OP_BLOCKWRITE:
            n = m[p + 3] >> 2
        elif op >= 0x80:
            n = m[p + 1] >> 2
        elif op in _OP_WORDS:
            n = _OP_WORDS[op]
        else:
            raise ValueError(f"unknown transaction opcode {op:#x} at body word {p}")
        if n == 0:
            raise ValueError(f"transaction opcode {op:#x} at body word {p} with a length of 0")
        p += n
    if p != len(m):
        raise ValueError(f"the transaction body ends inside an operation ({p} of {len(m)} words)")
    return out


def parts(words: np.ndarray) -> list[tuple[int, int]]:
    """(first word, words) of each part of a transaction (``Txn.cut``: each part's header gives its length, the next
    part starts on the next ``PART_ALIGN`` words); one part, the whole, for a transaction never cut."""
    w = np.asarray(words, np.uint32)
    out, at = [], 0
    while at < w.size:
        n = int(w[at + 3]) // 4
        if n < 4 or at + n > w.size:
            raise ValueError(f"transaction header at word {at}: {4 * n} bytes, {4 * (w.size - at)} left in the buffer")
        out.append((at, n))
        at = -(-(at + n) // PART_ALIGN) * PART_ALIGN
    return out


def op_words(words: np.ndarray) -> list[tuple[int, int]]:
    """(word index in ``words``, opcode) of each operation of a transaction (header included), in the order the array
    runs them: a transaction in parts (``parts``) has each part's operations behind the part's own header."""
    w = np.ascontiguousarray(words, np.uint32)
    return [(at + 4 + p, op) for at, n in parts(w) for p, op in op_offsets(w[at + 4:at + n])]


def decode(words: np.ndarray) -> list[tuple[str, dict[str, int]]]:
    """The operations of a transaction (``insts.bin`` words), for inspection and tests: (name, fields) each; the
    operations without fields of interest (no-ops, PDI loads) by name only, the others as ``op<opcode>``. A transaction
    in parts (``parts``): their operations in turn."""
    w = np.asarray(words, np.uint32)
    try:
        ps = parts(w)
    except (ValueError, IndexError):
        ps = []
    if len(ps) > 1:
        return [op for at, n in ps for op in decode(w[at:at + n])]
    n_ops, size = int(w[2]), int(w[3])
    if size != 4 * w.size:
        raise ValueError(f"transaction header: {size} bytes, {4 * w.size} in the buffer")
    ops = op_offsets(w[4:])
    if len(ops) != n_ops:
        raise ValueError(f"transaction header: {n_ops} operations, {len(ops)} in the body")
    out: list[tuple[str, dict[str, int]]] = []
    for p, op in ops:
        p += 4
        if op == OP_WRITE:
            fields = {"addr": int(w[p + 2]), "value": int(w[p + 4])}
        elif op in (OP_MASKWRITE, OP_MASKPOLL):
            fields = {"addr": int(w[p + 2]), "value": int(w[p + 4]), "mask": int(w[p + 5])}
        elif op == OP_BLOCKWRITE:
            fields = {"addr": int(w[p + 2]), "data": [int(x) for x in w[p + 4:p + (int(w[p + 3]) >> 2)]]}
        elif op == OP_TCT:
            a, b = int(w[p + 2]), int(w[p + 3])
            fields = {"direction": a & 0xFF, "row": (a >> 8) & 0xFF, "col": (a >> 16) & 0xFF,
                      "nrow": (b >> 8) & 0xFF, "ncol": (b >> 16) & 0xFF, "channel": b >> 24}
        elif op == OP_DDR_PATCH:
            fields = {"addr": int(w[p + 6]), "arg": int(w[p + 8]), "offset": int(w[p + 10]) | (int(w[p + 11]) << 32)}
        elif op == OP_UPDATE:
            fields = {"addr": int(w[p + 2]), "slot": int(w[p]) >> 8 & 0xFF, "func": int(w[p]) >> 16 & 0xFF}
        else:
            fields = {}
        out.append((_OP_NAMES.get(op, f"op{op:#x}"), fields))
    return out


def reported_op(health: Mapping[str, int] | None, n_ops: int) -> int | None:
    """The operation a failed dispatch's health reports (``DispatchError.health["txn_op_idx"]``) in a transaction of
    ``n_ops`` operations; None where the firmware reports none (``NO_OP_INDEX``) or an index outside it."""
    i = None if health is None else health.get("txn_op_idx")
    return i if i is not None and 0 <= i < n_ops else None


def no_op_note(health: Mapping[str, int] | None, n_ops: int) -> str:
    """What a DispatchError note says where ``reported_op`` has no operation."""
    return (f"{n_ops} operations; the firmware reports no operation index "
            f"(txn_op_idx {None if health is None else health.get('txn_op_idx')})")


def hang_note(words: np.ndarray, health: Mapping[str, int] | None, *, what: str) -> str:
    """A DispatchError note for ``what`` ran as the transaction ``words``: its size and the operations around the one
    the firmware reports, the last sync at or before it (a hang usually sits at a wait) with its tile and channel.
    Never raises: a transaction ``decode`` cannot read gets a plain note. A transaction in parts (``parts``): a note
    per part (the dispatch of any may have failed)."""
    try:
        if len(ps := parts(words)) > 1:
            return "; ".join(hang_note(words[at:at + n], health, what=f"{what}, part {k} of {len(ps)}")
                             for k, (at, n) in enumerate(ps))
        ops = decode(words)
    except (ValueError, IndexError):
        return f"{what}: {np.asarray(words).size} words, not decodable as a transaction"
    i = reported_op(health, len(ops))
    if i is None:
        return f"{what}: {no_op_note(health, len(ops))}"
    note = f"{what}: operations {max(i - 1, 0)} .. {i + 1} of {len(ops)} (txn_op_idx {i}): {ops[max(i - 1, 0):i + 2]}"
    if (wait := next(((k, f) for k in range(i, -1, -1) if (f := ops[k])[0] == "sync"), None)) is not None and \
            wait[0] != i:
        a = wait[1][1]
        note += (f"; the last sync before it: operation {wait[0]}, column {a['col']} (+{a['ncol'] - 1}), "
                 f"row {a['row']}, {_DIRECTION[a['direction']]} channel {a['channel']}")
    return note


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------


def verify_if_enabled(words: np.ndarray, *, queues: bool = True) -> None:
    """``verify`` when ``ARTLITE_VERIFY_TXN=1`` (never per dispatch: where a transaction is created or loaded)."""
    if settings.VERIFY_TXN.get():
        verify(words, queues=queues)


_DIRECTION = {S2MM: "S2MM", MM2S: "MM2S"}
_SHIM_BD_END = SHIM_BD0 + SHIM_BDS * BD_BYTES
_SHIM_QUEUES = {reg: (d, ch) for d in (S2MM, MM2S) for ch, reg in enumerate(QUEUE[d])}
_SHIM_STATUS = {reg: (d, ch) for d in (S2MM, MM2S) for ch, reg in enumerate(QUEUE_STATUS[d])}
_SHIM_CONTROLS = {reg: (d, ch) for d in (S2MM, MM2S) for ch, reg in enumerate(CTRL[d])}
_MEM_QUEUES = {base + 8 * ch + 4: (d, ch) for d, base in ((S2MM, MEM_S2MM_CTRL), (MM2S, MEM_MM2S_CTRL))
               for ch in range(6)}
_MEM_CONTROLS = {base + 8 * ch: (d, ch) for d, base in ((S2MM, MEM_S2MM_CTRL), (MM2S, MEM_MM2S_CTRL))
                 for ch in range(6)}


def verify(words: np.ndarray, *, queues: bool = True) -> None:
    """Check a finished transaction against the hazards that hang or corrupt the NPU (HardwareLimitError naming the
    operation index, and the channel or BD):

    - every shim BD blockwrite: AxQoS 0 (1 and 15 hang the NPU until a reboot, 8 changes nothing), the valid bit, a
      length, no iteration state, the dimension words' unused bits clear;
    - a task-complete token on a channel (a shim's or a memory tile's) only after the channel's token controller was
      written (else the token is lost, and the ``sync`` hangs);
    - ``queues``: the shim channels' task queues, modelled as the host sequencers drive them (``overlay.Sequence``): a
      push queues a task (with the BDs of its chain), a ``sync`` retires a channel's tasks up to its first token task
      (none: it would wait forever; several token tasks take several syncs), a poll of a channel's status register
      retires the oldest tasks until the status it waits for holds (``QUEUE_STATUS``: the oldest task runs, the
      others are queued); a channel never queues more than ``QUEUE_DEPTH`` tasks behind the one it runs (a push on a
      full queue is dropped), no BD is rewritten while a task that uses it is queued (the task would run with the new
      words), and no task is queued at the end (the next dispatch rewrites the BDs from its start). A sequencer whose
      waits the words do not show (``vision.seq``: the handover locks retire its tasks) verifies with ``queues=False``.
    """
    w = np.ascontiguousarray(words, np.uint32)
    if len(ps := parts(w)) > 1:  # (each part as a transaction of its own: nothing is queued across a cut)
        for at, n in ps:
            verify(w[at:at + n], queues=queues)
        return
    ops = op_offsets(w[4:])
    body = w[4:].tolist()
    problems: list[str] = []
    controlled: set[tuple[int, int, int, int]] = set()
    queue: dict[tuple[int, int, int], list[tuple[int, bool, tuple[int, ...]]]] = {}  # (col, dir, ch) -> its tasks
    chain: dict[tuple[int, int], int | None] = {}  # (col, BD) -> the BD its task continues with
    for i, (p, op) in enumerate(ops):
        if op == OP_BLOCKWRITE:
            addr = body[p + 2]
            col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
            if row != 0 or not SHIM_BD0 <= reg < _SHIM_BD_END:
                continue
            data = body[p + 4:p + (body[p + 3] >> 2)]
            for j, v in enumerate(data):
                r = reg + 4 * j
                if r >= _SHIM_BD_END:
                    break
                bd, k = divmod(r - SHIM_BD0, BD_BYTES)
                k //= 4
                bad = None
                if k == 0 and v == 0:
                    bad = "length 0"
                elif k == 3 and (v >> 30 or v & 0xFFFFF):
                    bad = f"word 3 = {v:#x}: bits 31:30 and 19:0 are zero"
                elif k == 5 and v & BD_QOS_MASK:
                    bad = f"AxQoS {(v >> 20) & 0xF} (must be 0: classes 1 and 15 hang the NPU)"
                elif k == 6 and v >> 26:
                    bad = f"word 6 = {v:#x}: Iteration_Current (bits 31:26) is not written"
                elif k == 7 and not v & BD_VALID:
                    bad = "valid bit clear"
                if bad is not None:
                    problems.append(f"operation {i}: shim BD {bd} of column {col}: {bad}")
                if k == 7:
                    chain[(col, bd)] = v >> 27 & 0xF if v & BD_USE_NEXT else None
            if queues:
                last = (min(reg + 4 * len(data), _SHIM_BD_END) - 1 - SHIM_BD0) // BD_BYTES
                for bd in range((reg - SHIM_BD0) // BD_BYTES, last + 1):
                    for (c, d, ch), tasks in queue.items():
                        for at, _, bds in tasks:
                            if c == col and bd in bds:
                                problems.append(f"operation {i}: shim BD {bd} of column {col} rewritten while operation "
                                                f"{at}'s task is queued on its {_DIRECTION[d]} "
                                                f"channel {ch}")
        elif op in (OP_WRITE, OP_MASKWRITE):
            addr, value = body[p + 2], body[p + 4]
            col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
            if row == 0 and reg in _SHIM_CONTROLS and value >> 8 & 0xFF:
                controlled.add((col, 0, *_SHIM_CONTROLS[reg]))
            elif row == 1 and reg in _MEM_CONTROLS and value >> 8 & 0xFF:
                controlled.add((col, 1, *_MEM_CONTROLS[reg]))
            elif op == OP_WRITE and row in (0, 1) and reg in (_SHIM_QUEUES if row == 0 else _MEM_QUEUES):
                d, ch = (_SHIM_QUEUES if row == 0 else _MEM_QUEUES)[reg]
                token = bool(value >> 31)
                if token and (col, row, d, ch) not in controlled:
                    problems.append(f"operation {i}: a token push on {_DIRECTION[d]} channel {ch} of "
                                    f"column {col} (row {row}) before the channel's token controller is written")
                if queues and row == 0:
                    bds, bd = [], value & 0xF
                    while len(bds) < SHIM_BDS and bd is not None:
                        bds.append(bd)
                        bd = chain.get((col, bd))
                    tasks = queue.setdefault((col, d, ch), [])
                    tasks.append((i, token, tuple(bds)))
                    if len(tasks) > QUEUE_DEPTH + 1:
                        problems.append(f"operation {i}: {len(tasks)} tasks on {_DIRECTION[d]} channel {ch} of "
                                        f"column {col} (at most {QUEUE_DEPTH} queued behind the one it runs)")
                        del tasks[0]
        elif op == OP_MASKPOLL and queues:
            addr, value, mask = body[p + 2], body[p + 4], body[p + 5]
            col, row, reg = addr >> 25, (addr >> 20) & 0x1F, addr & 0xFFFFF
            if row == 0 and reg in _SHIM_STATUS and mask & QUEUE_POLL[0]:
                d, ch = _SHIM_STATUS[reg]
                tasks = queue.get((col, d, ch), [])
                while tasks and ((len(tasks) - 1) << 20 | 1 << 19) & mask != value & mask:
                    del tasks[0]
        elif op == OP_TCT and queues:
            a, b = body[p + 2], body[p + 3]
            d, row0, col0 = a & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF
            nrow, ncol, ch = (b >> 8) & 0xFF, (b >> 16) & 0xFF, b >> 24
            for c in range(col0, col0 + ncol):
                for r in range(row0, row0 + nrow):
                    if r != 0:
                        continue
                    tasks = queue.get((c, d, ch), [])
                    k = next((k for k, t in enumerate(tasks) if t[1]), None)
                    if k is None:
                        problems.append(f"operation {i}: a sync on {_DIRECTION[d]} channel {ch} of "
                                        f"column {c} with no token task queued (it would wait forever)")
                    else:
                        del tasks[:k + 1]
    if queues:
        for (c, d, ch), tasks in queue.items():
            if tasks:
                problems.append(f"end: {len(tasks)} tasks still queued on {_DIRECTION[d]} channel {ch} "
                                f"of column {c} (the first from operation {tasks[0][0]}): the next dispatch rewrites "
                                f"their BDs")
    if problems:
        raise HardwareLimitError(f"{len(problems)} problems in a transaction of {len(ops)} operations:\n  "
                                 + "\n  ".join(problems[:8]) + ("\n  ..." if len(problems) > 8 else ""))

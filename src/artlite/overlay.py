"""Host-side runtime of the overlays, the designs that run on host-built transactions (``artlite.txn``): the decode
overlay (``decode.design`` and its models'), the vision overlay (``vision.design``).

``Sequence`` turns a list of DMA transfers (fills of a column's input streams, drains of its output streams) into
the transaction of a dispatch; ``sync`` closes a group of transfers that must complete before the next group is
issued (an output that the next phase reads back from DDR); ``part`` copies a group that an earlier transaction has;
the rules a transaction keeps are in the ``npu-overlay`` skill. ``OverlayDevice`` owns the compiled design's hardware
context and dispatches transactions on host buffers; ``Transaction`` keeps one in an instruction buffer of its
own, to be patched (``txn.bd_words``) and dispatched again (its last durations time a spin on the CPU of the NPU's
interrupts near its end: ``irq_cpu``); ``Transactions`` keeps those an owner runs again (a model's steps), the least
recently used of them given up where an instruction buffer does not fit (``heap_spare``: a device heap that cannot
grow, XRT's), or (a decode's steps) their buffers released, their words kept on the host (``Transaction.release``).
Where even then a transaction finds no room, ``OverlayDevice.transaction`` keeps its words on the host (``Streamed``),
copied into the device's stream buffer at each run. ``WeightBuffer`` packs
a weight image in a thread. ``npu_turn`` holds the NPU's turn between processes (``csrc/artlite/turn.h``) across a
check and the dispatches it decides.

The design's operator (``OverlayOperator``) names its streams: ``ENDPOINTS`` (stream -> (direction, shim
channel)), ``BD_BASE`` (stream -> the first of the shim BDs its transfers use in turn: 16 BDs per shim tile;
``BD_COUNT``: how many, default txn.QUEUE_DEPTH), ``PACKET`` (stream -> the packet id of its transfers on a
packet-switched channel), and checks with ``check_endpoints`` that the design gave each stream the channel it names.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import glob
import itertools
import os
import threading
import time
import weakref
from collections.abc import Callable, Generator, Hashable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import numpy as np

from . import _native, admission, backend, coredump, planning, portable, txn
from ._native import Buffer, Device, DispatchError, HeapFullError
from .build_dir import Build

if TYPE_CHECKING:
    from .decode.image import TileImage
    from .runtime import Program

SPIN_MARGIN_US = 1000  # a transaction's spin starts this long before its shortest recent duration
# A device's dispatches this far apart: the NPU may have been powered down in between (the driver suspends it 5 s after
# its last job, Linux's ``power/autosuspend_delay_ms``; Windows gates the array after ~4.5 s; a sleep of the whole
# system), and with it the array's memories (``OverlayDevice.set_prologue``). Well under those: a prologue on an array
# that kept its state takes 0.3 ms.
IDLE_S = 1.0
# The buffers the decode overlays' phases write their outputs to (DACT: a drafter's on the model's device), in 4 KB
# pages at any size (``OverlayDevice.alloc_all``; amdxdna backend): writes into a 2 MB page can slow the NPU's other
# streams down (a step of Llama 3.2 3B by 1 - 2.5%, of the 1B by 0.8%, of the 8B not at all). A prefill's buffers need
# the 2 MB pages: rows that each lie on another page (the weights: ``weights_in_small_pages``).
SMALL_PAGES = frozenset({"ACT", "DACT"})
WEIGHTS = frozenset({"W", "DW"})  # (an overlay's weight image, a drafter's on its device: ``alloc_weights``)
STRIX_HALO = ("0x1022", "0x17f0", "0x11")  # its NPU's PCI vendor, device, revision (Strix Point 0x10, Krackan 0x20)
HUGE_SPARE = 4 << 30  # free 2 MB pages that a weight image leaves to the other buffers (``weights_in_small_pages``)


@functools.cache
def irq_cpu() -> int:
    """The CPU that takes the NPU's completion interrupts (the amdxdna mailbox's, the most of them in
    /proc/interrupts), or -1 when unknown. A dispatch polls for its end there (``Transaction``): woken from its
    deepest C-state by the interrupt, that CPU would delay each completion by 0.3 - 0.8 ms."""
    try:
        with open("/proc/interrupts") as f:
            ncpu = len(f.readline().split())
            counts = [0] * ncpu
            for line in f:
                if "xdna_mailbox" in line:
                    for i, v in enumerate(line.split()[1:1 + ncpu]):
                        counts[i] += int(v)
    except (OSError, ValueError):
        return -1
    return counts.index(max(counts)) if any(counts) else -1


def weights_in_small_pages(nbytes: int, *, accel: str = "/sys/class/accel", buddyinfo: str = "/proc/buddyinfo") -> bool:
    """Whether a weight image of nbytes lies on 4 KB pages: on Strix Halo under Linux, where the memory lacks the free
    2 MB blocks for it. Once file cache fills the memory, the kernel moves other pages to make room for each 2 MB page,
    most of them in vain: 10 - 20 s of a load for 20 GB. Strix Halo's port to the DDR bounds the NPU's streams at the
    same 57 GB/s on both page sizes. Krackan Point's NPU reads slower over 4 KB pages (a decode's weight streams 72
    instead of 83 GB/s): it, and Strix Point's (not measured), always ask for 2 MB ones."""

    def read(path: str) -> str:
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return ""

    if not any(tuple(read(f"{dev}/{key}") for key in ("vendor", "device", "revision")) == STRIX_HALO
               for dev in glob.glob(f"{accel}/accel*/device")):
        return False
    # (a line per zone, "Node 0, zone Normal" and its free blocks of 4 KB, 8 KB, 16 KB ...: 2 MB from the tenth on)
    free = sum(int(n) << (12 + order) for line in read(buddyinfo).splitlines()
               for order, n in enumerate(line.split()[4:]) if order >= 9)
    return free < nbytes + HUGE_SPARE


def alloc_weights(device: Device, nbytes: int) -> Buffer:
    """A zeroed host buffer for a weight image (``Device.alloc_user_buffer``), its pages by
    ``weights_in_small_pages``."""
    return device.alloc_user_buffer(nbytes, small_pages=weights_in_small_pages(nbytes))


@contextlib.contextmanager
def npu_turn() -> Generator[None]:
    """This process's turn on the NPU meanwhile: no other process's dispatch runs between the dispatches inside (each
    pending dispatch holds it too, until a wait retires it)."""
    _native.turn_enter()
    try:
        yield
    finally:
        _native.turn_leave()


class OverlayOperator(Protocol):
    """What ``Sequence`` and ``OverlayDevice`` need of a design's operator (an ``ArtcOperator``)."""

    ENDPOINTS: ClassVar[dict[str, tuple[int, int]]]
    BD_BASE: ClassVar[dict[str, int]]
    BD_COUNT: dict[str, int]  # (``Sequence``'s, as ``BD_BASE``; empty unless a design sets them, with PACKET)
    PACKET: dict[str, int]
    program: Program | None  # (``compile`` sets it)

    def compile(self, device: object = None) -> object: ...

    def check_endpoints(self, insts: np.ndarray) -> None: ...


ARRAY = "A"  # (the stream whose tasks the array pushes too, ``Sequence.device_task``: the decode designs' "A")
# a column's DMA channel in a transaction: its shim's by stream, its memtile's by (direction, channel)
Channel = tuple[int, str | tuple[int, int]]


def bd_lines(at: np.ndarray) -> np.ndarray:
    """The cache lines of a transaction (byte offsets, no repeats: ``Transaction.flush_lines``) that hold the words
    ``ModelOverlay.bd_words`` writes of the BDs at the words ``at``."""
    return np.unique(np.concatenate([4 * at, 4 * at + 8]) & ~63)


class PatchRows:
    """Rows of ``width`` integers in the order they were added: the transfers of a transaction that its owner patches
    before a run. A row starts with a transfer's BD word index (``Sequence.fill``); what follows is the owner's."""

    def __init__(self, width: int):
        self.width = width
        self._rows: list[tuple[int, ...]] = []  # (the newest)
        self._arrays: list[np.ndarray] = []  # (those before them)

    def __len__(self) -> int:
        return sum(map(len, self._arrays)) + len(self._rows)

    def append(self, row: tuple[int, ...]) -> None:
        self._rows.append(row)

    def mark(self) -> int:
        """A place after the rows so far, for ``since`` (until ``array``, which joins them)."""
        if self._rows:
            self._arrays.append(np.array(self._rows, np.int64))
            self._rows = []
        return len(self._arrays)

    def since(self, mark: int) -> np.ndarray:
        """The rows added after ``mark``: (rows, width), a copy."""
        self.mark()
        return np.concatenate([np.empty((0, self.width), np.int64), *self._arrays[mark:]])

    def put(self, rows: np.ndarray) -> None:
        """Add rows (an array that becomes this object's)."""
        self.mark()
        self._arrays.append(rows)

    def array(self) -> np.ndarray:
        """Every row so far: (rows, width)."""
        if self.mark() != 1:
            self._arrays = [self.since(0)]
        return self._arrays[0]


@dataclasses.dataclass(frozen=True, eq=False)
class Piece:
    """What a part of a transaction adds to it, from one state of its sequencer to the next (``Sequence.part``)."""

    words: np.ndarray  # (its operations', as first issued; each operation's first word)
    starts: np.ndarray
    tokens: list[tuple[Channel, int]]  # (the tasks queued before it that its waits give a token: their places)
    # the tasks whose BDs follow those before the part: the words with the BD's register and with its number (the push),
    # the channel (an index into ``channels``), the BD's place among the channel's
    bd_at: np.ndarray
    push_at: np.ndarray
    channel: np.ndarray
    bd: np.ndarray
    channels: list[Channel]
    first: np.ndarray  # (per channel: its tasks before the part, its BDs)
    count: np.ndarray
    # the state after it: per channel its tasks (how many more; of a channel in ``restarts``: how many since then) and its
    # queue (numbers of the part's operations; of tasks queued before it their places from the end, negative)
    tasks: list[tuple[Channel, int]]
    queued: list[tuple[Channel, list[int | None]]]
    restarts: dict[Channel, int]
    rest: tuple[dict, bool]  # (``_bds``, ``_array_tasks``)
    rows: list[np.ndarray]  # (what it adds to the caller's ``PatchRows``, the BD word indices from its first word)
    result: Any


class Sequence:
    """The transaction of one dispatch, built from stream transfers.

    ``fill`` / ``drain`` return the word index of the transfer's BD in ``words()`` (``drain``: in a one-element list):
    its length and address may be rewritten there before another dispatch (``txn.bd_words``)."""

    def __init__(self, op: OverlayOperator, *, inputs: tuple[str, ...] = ()):
        """Every transfer is issued at once; a channel with 4 tasks first waits for its oldest (``_room``): the
        transaction runs ahead of the array, ``sync`` waits for the drains only. A task carries a task-complete token
        only when a wait needs it (its push is patched when the wait is issued): a channel completes its tasks in order,
        so one wait per channel covers its earlier tasks too, and every waited token costs the firmware ~0.36 us (a sync
        that waits for each of a phase's 2-3 drains per column costs a phase boundary ~5 us). ``inputs``: fill streams
        the drains of every sync depend on (a phase's inputs, not weight runs that span phases): a sync waits for them
        first, one wait per run of columns, while the phase still runs, so the next phase's fills after the sync find
        empty queues instead of each waiting for its column's oldest (Gemma's step: 1366 waits instead of 3751, 0.2 ms
        less).

        A task the array pushes itself (``device_task``: control packets that write and push BDs the host does not
        use) takes a queue slot without a token: the channel's later host task's token covers it."""
        self.op = op
        self.txn = txn.Txn()
        self.inputs = inputs
        self._packet = op.PACKET
        # (a new field that later words depend on belongs in ``_state``, and in ``Piece`` where a part changes it)
        # the BDs that a stream's tasks take in turn (a memtile channel's: ``mem_task``), in every column
        self._bds: dict[str | tuple[int, int], range] = {
            s: range(b, b + op.BD_COUNT.get(s, txn.QUEUE_DEPTH)) for s, b in op.BD_BASE.items()}
        self._tasks: dict[Channel, int] = {}  # (per channel its tasks so far, since its last ``restart``)
        self._restarts: dict[Channel, int] = {}  # (per channel the operations before the ``part``'s first ``restart``)
        # per channel in use (``_queue``) the push ops not waited for (None: a task the array pushed)
        self._queued: dict[Channel, list[int | None]] = {}
        self._array_tasks = False  # (``device_task`` was used: the words do not show those tasks' retirement)

    def fill(self, stream: str, col: int, address: int, nbytes: int, dims: tuple | None = None, repeat: int = 1,
             iteration: tuple[int, int] | None = None, *, packet: bool | int = True,
             acquire: tuple[int, int] | None = None) -> int:
        """Read ``nbytes`` at the device address into a column's A or X stream (``dims``: gathered,
        see ``txn.Txn.shim_bd``), ``repeat`` times in a row (``iteration``: each from a further address). On a
        packet-switched stream (``PACKET``) the fill gets the stream's packet header unless ``packet``
        is False (words that carry their own headers: control packets) or another packet id (a separate route);
        acquire (shim lock, value): the task waits for the lock."""
        assert self.op.ENDPOINTS[stream][0] == txn.MM2S, stream
        pid = self._packet.get(stream) if packet is True else None if packet is False else packet
        return self._task(stream, col, address, nbytes, dims, repeat, iteration, packet=pid, acquire=acquire)

    def drain(self, stream: str, col: int, address: int, nbytes: int, dims: tuple | None = None,
              repeat: int = 1, iteration: tuple[int, int] | None = None, *,
              release: tuple[int, int] | None = None) -> list[int]:
        """Write the next ``nbytes`` of a column's output stream to the device address (``dims``:
        scattered), issued at once; the returned one-element list holds its BD's word index. release (shim lock,
        value): added to the lock when the transfer is done."""
        assert self.op.ENDPOINTS[stream][0] == txn.S2MM, stream
        return [self._task(stream, col, address, nbytes, dims, repeat, iteration, release=release)]

    def _task(self, stream: str, col: int, address: int, nbytes: int, dims: tuple | None, repeat: int,
              iteration: tuple[int, int] | None = None, *, packet: int | None = None,
              acquire: tuple[int, int] | None = None, release: tuple[int, int] | None = None) -> int:
        """A transfer, after waiting for the channel's oldest when 4 are queued (or as many host tasks as the stream
        has BDs)."""
        direction, channel = self.op.ENDPOINTS[stream]
        key, bds, q = (col, stream), self._bds[stream], self._queue(col, stream)
        if len(q) >= len(bds) or len(q) >= txn.QUEUE_DEPTH:
            self._room(stream, col, txn.QUEUE_DEPTH - 1, host=len(bds) - 1)
        k = self._tasks.get(key, 0)
        self._tasks[key] = k + 1
        at = self.txn.shim_task(col, direction, channel, bds[k % len(bds)], address=address, nbytes=nbytes, dims=dims,
                                iteration=iteration, packet=packet, acquire=acquire, release=release, repeat=repeat)
        q.append(self.txn.n_ops - 1)
        return at

    def _queue(self, col: int, stream: str) -> list[int | None]:
        """A shim channel's queue; the channel's first use routes its tasks' tokens to the firmware."""
        q = self._queued.get((col, stream))
        if q is None:
            q = self._queued[col, stream] = []
            self.txn.token_controller(col, *self.op.ENDPOINTS[stream])
        return q

    def _room(self, stream: str, col: int, most: int, *, host: int = txn.QUEUE_DEPTH) -> None:
        """Wait for a column's oldest tasks of a stream until its queue holds at most ``most``, ``host`` of them the
        host's: where the queue holds host tasks alone, a poll of the channel's status until all but its newest 2 are
        complete (``txn.QUEUE_POLL``: ~0.1 us of the firmware's, and it frees 2 tasks); else (the array's tasks reach
        the queue when the array pushes them, which its status shows and the words do not) a token on the oldest host
        task and a wait for it (~0.36 us), which retires the array's tasks before it too."""
        direction, channel = self.op.ENDPOINTS[stream]
        queued = self._queue(col, stream)
        while len(queued) > most or len(queued) - queued.count(None) > host:
            if None not in queued:
                keep = min(most, host, 2)
                self.txn.maskpoll32(txn.tile_address(col, 0, txn.QUEUE_STATUS[direction][channel]), 0,
                                    txn.QUEUE_POLL[keep])
                del queued[:len(queued) - keep]
                continue
            i = next(i for i, e in enumerate(queued) if e is not None)  # (the array's tasks carry no token)
            self.txn.set_token(queued[i])
            del queued[:i + 1]
            self.txn.sync(col=col, direction=direction, channel=channel)

    def mem_task(self, col: int, direction: int, channel: int, bds: range, words: list[int]) -> int:
        """A memtile task: its BD's words (``txn.mem_bd_words``) written at the next BD of ``bds`` (a pool the design
        leaves the channel: a BD is rewritten once the task that last ran it completed, so a channel queues at most as
        many tasks as its pool has BDs), pushed on the channel. Returns the push's operation number."""
        key = (col, (direction, channel))
        q = self._queued.get(key)
        if q is None:
            q = self._queued[key] = []
            self._bds = self._bds | {key[1]: bds}
            self.txn.mem_token_controller(col, direction, channel)
        assert self._bds[key[1]] == bds, f"memtile channel {key}: {bds}, another pool than its tasks before"
        while len(q) >= min(txn.QUEUE_DEPTH, len(bds)):
            self.txn.set_token(q.pop(0))
            self.txn.sync(col=col, direction=direction, channel=channel, row=1)
        k = self._tasks.get(key, 0)
        self._tasks[key] = k + 1
        bd = bds[k % len(bds)]
        self.txn.mem_bd(col, bd, words)
        push = self.txn.mem_push(col, direction, channel, bd)
        q.append(push)
        return push

    def mem_sync(self, col: int, direction: int, channel: int) -> None:
        """Wait for the memtile channel's tasks so far (``mem_task``: a token on its last one)."""
        q = self._queued.get((col, (direction, channel)))
        if q:
            self.txn.set_token(q[-1])
            q.clear()
            self.txn.sync(col=col, direction=direction, channel=channel, row=1)

    def _retire_mem(self) -> None:
        """Wait for every queued memtile task (a token on each channel's last one)."""
        for col, stream in list(self._queued):
            if isinstance(stream, tuple):
                self.mem_sync(col, *stream)

    def device_task(self, col: int) -> None:
        """A task of stream ``ARRAY`` that the array pushes (into the column's queue, without a token) after the
        transfers issued so far; the queue keeps a slot for it."""
        self._room(ARRAY, col, txn.QUEUE_DEPTH - 1)
        self._queued[col, ARRAY].append(None)
        self._array_tasks = True

    def array_tasks(self, col: int) -> int:
        """The array's tasks of a column's stream ``ARRAY`` not known complete (``device_task``, ``device_done``): a
        wait for a later host task retires them."""
        return self._queued.get((col, ARRAY), []).count(None)

    def device_done(self, col: int) -> None:
        """The array's tasks of the column's stream ``ARRAY`` are complete (a sync waited for outputs that consumed
        them), and so are the tasks queued before them: no wait for those."""
        q = self._queued.get((col, ARRAY), [])
        if None in q:
            del q[:len(q) - q[::-1].index(None)]

    def _retire(self, streams: list[str], only: tuple[int, ...] | None = None) -> None:
        """Wait for every queued task of the streams (only: of those columns): a token on each channel's last
        one, one wait per run of columns."""
        for stream in streams:
            direction, channel = self.op.ENDPOINTS[stream]
            cols = sorted(c for (c, s), q in self._queued.items() if s == stream and q and (only is None or c in only))
            for c in cols:
                last = self._queued[(c, stream)][-1]
                assert last is not None, f"stream {stream}, column {c}: no host task after the array's to wait for"
                self.txn.set_token(last)
                self._queued[(c, stream)].clear()
            start = 0
            for i in range(1, len(cols) + 1):
                if i == len(cols) or cols[i] != cols[i - 1] + 1:
                    self.txn.sync(col=cols[start], direction=direction, channel=channel, ncol=i - start)
                    start = i

    def wait_fills(self, cols: tuple[int, ...]) -> None:
        """Wait for the columns' fills of stream ``ARRAY`` (a fill of another column may follow them into its memtile:
        a packet-switched stream's sources keep no order between them)."""
        self._retire([ARRAY], cols)

    def sync(self, fills: bool = False) -> None:
        """Wait for the drains issued so far (a channel's last drain carries the token), and with ``fills`` for the
        fills: the transaction's end. The fills issued before are complete after the drains as well: their data
        produced these outputs."""
        drains = [s for s, (d, _) in self.op.ENDPOINTS.items() if d == txn.S2MM]
        fill_streams = [s for s, (d, _) in self.op.ENDPOINTS.items() if d == txn.MM2S and s not in self.inputs]
        self._retire([*self.inputs, *drains, *(fill_streams if fills else [])])
        if fills:
            self._retire_mem()

    def reserve(self, stream: str) -> None:
        """The stream's last BD is the caller's (``txn``'s ``shim_bd``): its transfers, none so far, take the others."""
        assert not any(s == stream for _, s in self._tasks), stream
        self._bds = self._bds | {stream: self._bds[stream][:-1]}

    def restart(self, *streams: str, done: bool = False) -> None:
        """The streams' next transfers take their first BDs again, in every column: all their tasks are complete, as the
        waits so far show, or (``done``) the caller answers for them: a wait of its own, and no further transfer of the
        streams before a wait that covers a task still queued."""
        for key, queued in self._queued.items():
            if key[1] in streams:
                if done:
                    queued.clear()
                assert not queued, key
                self._tasks[key] = 0
                self._restarts.setdefault(key, self.txn.n_ops)

    def complete(self, stream: str, col: int, *, keep: int) -> tuple[int, ...]:
        """Wait until all but the newest ``keep`` (2 at most) of a column's tasks of a stream are complete; those ones'
        BDs."""
        self._room(stream, col, keep)
        bds, k = self._bds[stream], self._tasks.get((col, stream), 0)
        return tuple(bds[(k - 1 - i) % len(bds)] for i in range(min(keep, k)))

    # ------------------------------------------------------------------
    # Parts that several transactions have
    # ------------------------------------------------------------------

    def part[T](self, pieces: dict[Hashable, Piece], key: Hashable, issue: Callable[[], T], *rows: PatchRows) -> T:
        """A part of the transaction whose transfers follow from ``key`` and this sequencer's state (``_state``) alone:
        ``issue`` issues them. Where ``pieces`` (the owner's: the parts its transactions have so far) holds the part from
        the same state, its words are copied, with the BDs that are next here: the words that ``issue`` would write, in
        a tenth of its time. ``rows``: those ``issue`` adds to. Returns what ``issue`` returned as it issued them: nothing
        that follows from the part's place (a BD's word index goes into ``rows``)."""
        state = self._state()
        p = pieces.get((key, state))
        if p is None:
            before = self.txn.n_ops, dict(self._tasks), {k: list(q) for k, q in self._queued.items()}
            at, marks = self.txn.n_words, [r.mark() for r in rows]
            outer, self._restarts = self._restarts, {}
            result = issue()
            added = [r.since(m) for r, m in zip(rows, marks, strict=True)]
            for a in added:
                a[:, 0] -= at
            pieces[key, state] = self._cut(*before, rows=added, result=result)
            self._restarts |= outer  # (an outer part's first ones)
            return result
        op, queued = self.txn.n_ops, self._queued
        for k, j in p.tokens:
            self.txn.set_token(queued[k][j])
        words, by = p.words, (np.array([self._tasks.get(k, 0) for k in p.channels], np.int64) - p.first) % p.count
        if by.any():
            words, move = words.copy(), (p.bd + by[p.channel]) % p.count[p.channel] - p.bd
            words[p.bd_at] += (txn.BD_BYTES * move).astype(np.uint32)  # (a memtile's BDs are as far apart)
            words[p.push_at] += move.astype(np.uint32)
        at = self.txn.put(words, p.starts)
        for k, n in p.tasks:
            self._tasks[k] = n if k in p.restarts else self._tasks.get(k, 0) + n
        for k, i in p.restarts.items():
            self._restarts.setdefault(k, op + i)
        for k, q in p.queued:
            old = queued.get(k, [])
            queued[k] = [e if e is None else op + e if e >= 0 else old[e] for e in q]
        self._bds, self._array_tasks = p.rest
        for r, added in zip(rows, p.rows, strict=True):
            if len(added):
                added = added.copy()
                added[:, 0] += at
                r.put(added)
        return p.result

    def _state(self) -> Hashable:
        """What the words of the next transfers depend on, the numbers of the channels' BDs aside."""
        return (tuple([(k, tuple([e is None for e in q])) for k, q in self._queued.items()]), tuple(self._bds.items()),
                self._array_tasks)

    def _cut(self, op: int, tasks: dict[Channel, int], queued: dict[Channel, list[int | None]], *,
             rows: list[np.ndarray], result: object) -> Piece:
        """The operations from number ``op`` on as a piece (``tasks``, ``queued``: the state before them)."""
        words, starts = self.txn.since(op)
        channels = list(self._tasks)
        push = np.array([self._push_register(k) for k in channels], np.uint32)
        order = np.argsort(push)
        first = np.array([tasks.get(k, 0) for k in channels], np.int64)
        count = np.array([len(self._bds[s]) for _, s in channels], np.int64)
        base = np.array([self._bds[s][0] for _, s in channels], np.int64)
        end = np.array([self._restarts.get(k, self.txn.n_ops) for k in channels], np.int64) - op
        # (the pushes of the channels' own BDs, each right after its BD's write: not a caller's of another BD, nor those
        # after a restart, whose BDs are the same wherever the part goes)
        i = np.flatnonzero((words[starts] == txn.OP_WRITE) & np.isin(words[starts + 2], push))
        c = order[np.searchsorted(push[order], words[starts[i] + 2])]
        bd = (words[starts[i] + 4] & 0x3F).astype(np.int64) - base[c]
        own = (bd >= 0) & (bd < count[c]) & (i < end[c])
        i, c, bd = i[own], c[own], bd[own]
        return Piece(
            words=words, starts=starts, bd_at=starts[i - 1] + 2, push_at=starts[i] + 4, channel=c, bd=bd,
            channels=channels, first=first, count=count,
            tokens=[(k, j) for k, q in queued.items() for j, e in enumerate(q) if e is not None and self.txn.has_token(e)],
            tasks=[(k, n if k in self._restarts else n - tasks.get(k, 0)) for k, n in self._tasks.items()],
            queued=[(k, [e if e is None else e - op if e >= op else queued[k].index(e) - len(queued[k]) for e in q])
                    for k, q in self._queued.items()],
            restarts={k: i - op for k, i in self._restarts.items()},
            rest=(self._bds, self._array_tasks), rows=rows, result=result)

    def _push_register(self, key: Channel) -> int:
        """The register of a channel's task queue."""
        col, stream = key
        if isinstance(stream, tuple):
            return txn.tile_address(col, 1, txn.mem_queue(*stream))
        direction, channel = self.op.ENDPOINTS[stream]
        return txn.tile_address(col, 0, txn.QUEUE[direction][channel])

    def words(self) -> np.ndarray:
        assert not any(self._queued.values()), "tasks whose tokens are not waited for (sync(fills=True))"
        words = self.txn.words()
        # the queue model sees only the host's tasks: the array's own (``device_task``) retire without a trace
        txn.verify_if_enabled(words, queues=not self._array_tasks)
        return words


class OverlayDevice:
    """The compiled decode design on the NPU and its host buffers."""

    _last_array: ClassVar[object] = None  # (the hardware context's of this process's last dispatch: ``set_prologue``)
    after: Callable[[], None] | None = None  # (run after each dispatch that ended: ``decode.pages``' ARTLITE_PAGE_CHECK)
    _prog: Program  # (the op's)
    _packets: Buffer | None = None  # (what the prologue streams, where it is a swap: ``_swap``)
    _turned = 0  # (between how many designs)

    def __init__(self, op: OverlayOperator, *, device: object = None, beside: OverlayDevice | None = None):
        """device: an ``artlite.Device`` to share (buffers of both designs, one per hardware context). beside: a device
        whose dispatches alternate with this one's (a drafter's: its model's): one ``artlite.Device``, and one hardware
        context if the designs can take turns in it (``swap``). An op that another OverlayDevice attached keeps its
        program: the devices' dispatches share its hardware context (a second context of the same design would make every
        switch between them a reconfiguration)."""
        self.op = op
        device = device if beside is None else beside.device
        if op.program is None or device is not None and op.program.device is not device:
            op.compile(device=device)
        prog = op.program
        prog.ensure_loaded()
        op.check_endpoints(prog.build.insts())
        self.device, self._prog = prog.device, prog  # ty: ignore[invalid-assignment]  # (``compile`` set it)
        self._pages: np.ndarray | None = None  # (``set_prologue``'s transaction)
        if beside is not None:
            self._join(beside._prog)
        if backend.ADDRESSES_NEED_CONTEXT:
            prog.kernel()
        self.buffers: dict[str, Buffer] = {}
        # (names that stand for other buffers: a model's selected sequence's, ``decode.model.ModelOverlay.select``)
        self.alias: dict[str, str] = {}
        # (``submit``: the running one, its start, whether the prologue was queued ahead of it)
        self._submitted: tuple[Transaction | Streamed, float, bool] | None = None
        self._prologue: Transaction | None = None
        self._stream: Buffer | None = None  # (the instruction buffer ``Streamed`` transactions run from: ``_staged``)
        self._turns = -1  # (``turn_foreign`` at the last dispatch)
        self._last = -IDLE_S  # (``portable.uptime`` at the last dispatch's end)
        self.pages: tuple[coredump.Pages, ...] = ()  # (``watch_pages``)

    @property
    def stale(self) -> bool:
        """Whether the array may have lost the design's state since its prologue last ran (``set_prologue``): of the
        hardware context, so of every device on it (whoever ran another context marks one of them). Devices of one
        design: either one's prologue brings the state back for both. Designs that take turns (``beside``): a prologue
        brings back only its own design's, and ``ContextArray.held`` says whose the array holds."""
        return self._prog.array.stale

    @stale.setter
    def stale(self, value: bool) -> None:
        self._prog.array.stale = value

    @property
    def build(self) -> Build:
        """The compiled design's build."""
        return self._prog.build

    def set_prologue(self, words: np.ndarray) -> None:
        """A transaction run before the next dispatch whenever the array may have lost the state the design keeps on it
        beyond its configuration (code pages' stores: ``paging.Store``): another hardware context ran on the device, of
        this process (another overlay device's: noticed, ``_last_array``; any other's: its owner then sets ``stale``) or
        of another (the NPU's turn says so: ``npu_turn``; another program's: ``portable.FOREIGN_CONTEXTS``), one was
        created (counted with the turns), a dispatch failed (the driver's recovery resets the context), or the device's
        last dispatch ended ``IDLE_S`` ago (the NPU powered down since: the context comes back with its configuration
        alone). It is queued ahead of the dispatch, with no wait between them. Where designs take turns in the context
        (``beside``), the prologue is the design's swap, which holds this state, and also runs after another's
        dispatch. Stale from here on."""
        self._pages = words
        if self._prog.array.designs:
            self._swap()
        else:
            self._prologue = Transaction(self, words)
        self.stale = True

    def _join(self, host: Program) -> None:
        """Take turns with the designs of ``host``'s hardware context, if this one can (``swap.Design.turns``)."""
        from . import swap  # (its ``operators.fused`` imports this module)

        prog, designs = self._prog, host.array.designs
        if prog.context is not None or prog.array is host.array:  # (another device's too: its context stays)
            return
        new = {p.build.path: swap.Design.of(p.build) for p in ([prog] if designs else [host, prog])}
        if all(d.turns for d in new.values()):
            prog.share(host)
            designs.update(new)

    def _swap(self) -> None:
        """The prologue where designs take turns: the swap to this one from any of them."""
        from . import swap

        designs = self._prog.array.designs
        s = swap.swap(designs[self._prog.build.path], designs.values(), self._pages)
        self._packets = self.device.alloc_host_buffer(s.nbytes)
        address = txn.device_address(self._packets, 0, self._prog.context)
        self._prologue, self._turned = Transaction(self, s.place(self._packets.map(), address)), len(designs)
        self._packets.sync_to_device(s.nbytes, 0)

    def watch_pages(self, pagers: Iterable[Any]) -> None:
        """The code pages the design's cores load (``paging.Pager``s): a hang's report names the page each core runs
        (``coredump``; a long dispatch's wait reads their state words)."""
        self.pages = tuple(coredump.Pages.of(pg) for pg in pagers)
        self._prog.watch((c, r, p.state) for p in self.pages for c, r in p.cores)

    def designs(self) -> list[coredump.Design]:
        """What a hang's report names addresses by (``coredump.annotate``)."""
        return [coredump.Design(self.build, pages=self.pages)]

    def open(self) -> Any:
        """The hardware context's Kernel, the context created now if it is not yet (else at the first dispatch): before a
        timed dispatch, as the first context of a process wakes the NPU (~40 ms)."""
        return self._prog.kernel()

    def _fresh(self, kernel: Any, bufs: list[Buffer]) -> bool:
        """Queue the prologue (in the NPU's turn, before a dispatch) when the array may have lost the design's state
        or holds another design (``set_prologue``); returns whether it did. After an idle gap, all of its wake
        dispatches but the last run first, blocking (``portable.WAKE_DISPATCHES``)."""
        array, turns, seen = self._prog.array, _native.turn_foreign(), self._turns
        other = OverlayDevice._last_array not in (None, array)
        OverlayDevice._last_array, self._turns = array, turns
        if self._turned != len(array.designs):  # (another design joined the context since)
            self._swap()
        if self._prologue is None:
            return False
        idle = portable.uptime() - self._last >= IDLE_S
        turned = bool(array.designs) and array.held != self._prog.build.path
        if not (array.stale or idle or turns != seen or other or turned or portable.FOREIGN_CONTEXTS):
            return False
        array.stale, array.held = True, None  # (until it is queued)
        bufs = bufs if self._packets is None else [self._packets]
        try:
            for _ in range(portable.WAKE_DISPATCHES - 1 if idle else 0):
                kernel.dispatch(self._prologue.buffer, bufs)
        except DispatchError as e:
            self._note(e, self._prologue, what=f"the prologue's transaction ({self._prologue_of})")
            coredump.annotate(e, self.designs)
            raise
        kernel.dispatch_async(self._prologue.buffer, bufs)
        array.stale, array.held = False, self._prog.build.path
        return True

    @property
    def _prologue_of(self) -> str:
        """What the prologue brings (an error's note)."""
        return "code pages" if self._packets is None else "the design and its code pages"

    def alloc(self, name: str, nbytes: int) -> np.ndarray:
        """A zeroed host buffer the NPU can read and write; returns its uint8 view. The NPU's DMA
        bypasses the CPU caches: ``flush`` what the host wrote before a dispatch reads it, ``fetch``
        what a dispatch wrote before the host reads it."""
        assert name not in self.buffers and nbytes % 4 == 0, name
        self.buffers[name] = self.device.alloc_host_buffer(nbytes)
        return self.buffers[name].map()

    def free(self, name: str) -> None:
        """Drop a host buffer (``alloc``'s): its memory is freed once no view of it is left. No dispatch may be running,
        and no transaction run later may address it."""
        assert self._submitted is None, "a transaction is running"
        del self.buffers[name]

    def alloc_all(self, sizes: Mapping[str, int]) -> None:
        """Zeroed host buffers by name (as ``alloc``), those of ``sizes`` the device lacks, allocated together. On the
        XRT backend buffers allocated together are one XRT buffer of exactly their size, and a command lists at most 5
        (``backend``): an overlay's buffers and those of its prefill cost a command one, whatever their sizes, where a
        buffer allocated alone lies in a shared 1 GB region that is pinned whole, or in a dedicated one from 256 MB on.
        On the amdxdna backend those ``SMALL_PAGES`` names get 4 KB pages, and a weight image (``WEIGHTS``) a buffer of
        ``alloc_weights``."""
        new = {name: n for name, n in sizes.items() if name not in self.buffers}
        assert all(n % 4 == 0 for n in new.values()), new
        assert all(self.buffers[name].size >= n for name, n in sizes.items() if name not in new), sizes
        if not backend.XRT:
            for name in [name for name in new if name in WEIGHTS]:
                self.buffers[name] = alloc_weights(self.device, new.pop(name))
        small = [i for i, name in enumerate(new) if name in SMALL_PAGES]
        self.buffers |= zip(new, self.device.alloc_host_buffers(list(new.values()), small))

    def adopt(self, name: str, buffer: Buffer) -> np.ndarray:
        """A buffer allocated elsewhere on this device (e.g. in a thread); returns its uint8 view."""
        assert name not in self.buffers, name
        self.buffers[name] = buffer
        return buffer.map()

    def named(self, name: str) -> Buffer:
        """The buffer a name stands for (another name's buffer where ``alias`` maps it, else the name's own)."""
        return self.buffers[self.alias.get(name, name)]

    def view(self, name: str, *, own: bool = False) -> np.ndarray:
        """A buffer's bytes (``own``: of the buffer of that name itself, whatever the name stands for: ``alias``)."""
        return (self.buffers[name] if own else self.named(name)).map()

    def flush(self, name: str, offset: int = 0, nbytes: int | None = None, *, own: bool = False) -> None:
        """Host writes of a buffer range -> DDR (``own``: ``view``'s)."""
        b = self.buffers[name] if own else self.named(name)
        b.sync_to_device(b.size - offset if nbytes is None else nbytes, offset)

    def flush_lines(self, name: str, offsets: np.ndarray) -> None:
        """Host writes of a buffer's scattered bytes (byte offsets, in any order) -> DDR, line by line: per S and
        position the steps rewrite a few bytes of buffers whose whole span would take milliseconds to flush."""
        self.named(name).sync_lines(np.unique(np.asarray(offsets, np.int64).ravel() & ~63))

    def flush_at(self, name: str, lines: np.ndarray) -> None:
        """``flush_lines`` of line offsets given without repeats (int64)."""
        self.named(name).sync_lines(lines.ravel())

    def fetch(self, name: str, offset: int = 0, nbytes: int | None = None, *, own: bool = False) -> None:
        """Drop the CPU's cached copy of a buffer range the NPU wrote (``own``: ``view``'s)."""
        b = self.buffers[name] if own else self.named(name)
        b.sync_from_device(b.size - offset if nbytes is None else nbytes, offset)

    def address(self, name: str, offset: int = 0, *, own: bool = False) -> int:
        """Device address of a byte of a buffer (for ``Sequence.fill`` / ``drain``); ``own``: of the buffer of that
        name itself, whatever the name stands for (``alias``)."""
        return txn.device_address(self.buffers[name] if own else self.named(name), offset, self._prog.context)

    def dispatch(self, transaction: Transaction) -> None:
        """Run a transaction; blocking. The DispatchError of a transaction the driver's hang detection stopped names
        the operations where the firmware was."""
        with npu_turn():
            kernel, bufs = self._prog.kernel(), list(self.buffers.values())
            queued = self._fresh(kernel, bufs)
            buffer, nbytes = self._staged(transaction)
            try:
                t0 = time.perf_counter()
                kernel.dispatch(buffer, bufs, spin_after_us=transaction.spin_after_us(), spin_cpu=irq_cpu(),
                                instr_bytes=nbytes)
            except DispatchError as e:
                self._failed(e, transaction, queued)
                raise
            finally:
                self._last = portable.uptime()
        transaction.durations.append(time.perf_counter() - t0)
        if self.after is not None:
            self.after()

    def submit(self, transaction: Transaction | Streamed) -> None:
        """Start a transaction and return: ``wait`` waits for it (the host prepares the next one meanwhile)."""
        assert self._submitted is None, "a transaction is running"
        with npu_turn():
            kernel, bufs = self._prog.kernel(), list(self.buffers.values())
            queued = self._fresh(kernel, bufs)
            buffer, nbytes = self._staged(transaction)
            t0 = time.perf_counter()
            kernel.dispatch_async(buffer, bufs, instr_bytes=nbytes)
            self._submitted = (transaction, t0, queued)

    def transaction(self, words: np.ndarray) -> Transaction | Streamed:
        """A transaction of ``words`` in an instruction buffer of its own; where that buffer does not fit, even after
        the process gave up what it can build again (``heap_spare``), its words on the host (``Streamed``). A DiT
        program's dispatches take 45 MB at 1M pixels and 185 MB at 4M: Linux before 7.2 gives a process one device
        heap of 64 MB, which XRT's buffers fill as well (it places them in the driver's heap), and a heap that grows
        stops at 512 MB."""
        try:
            return Transaction(self, words)
        except HeapFullError:
            return Streamed(words)

    def _staged(self, transaction: Transaction | Streamed) -> tuple[Buffer, int]:
        """The instruction buffer a transaction runs from and its length (0: the whole buffer): its own, or a streamed
        (or released) one's words copied into the stream buffer (as large as the largest streamed so far; one
        transaction runs at a time: ``submit``)."""
        if not isinstance(transaction, Streamed) and transaction.buffer is not None:
            return transaction.buffer, 0
        words = transaction.words
        if self._stream is None or self._stream.size < words.nbytes:
            self._stream = None  # (the smaller one given back first)
            self._stream = self.device.alloc_insts_buffer(words.nbytes)
        self._stream.map().view(np.uint32)[:words.size] = words
        self._stream.sync_to_device(words.nbytes, 0)
        return self._stream, words.nbytes

    @property
    def running(self) -> bool:
        """A submitted transaction not waited for yet (``submit``)."""
        return self._submitted is not None

    def wait(self) -> None:
        """Wait for the submitted transaction (``submit``), polling near its end as ``dispatch`` does."""
        assert self._submitted is not None, "no submitted transaction"
        transaction, t0, queued = self._submitted
        self._submitted = None
        try:
            self._prog.kernel().dispatch_wait(spin_after_us=transaction.spin_after_us(), spin_cpu=irq_cpu())
            transaction.durations.append(time.perf_counter() - t0)
        except DispatchError as e:
            self._failed(e, transaction, queued)
            raise
        finally:
            self._last = portable.uptime()
        if self.after is not None:
            self.after()

    def read_word(self, col: int, row: int, address: int) -> int:
        """A word of a tile's memory or registers (``address`` in the tile's space: a core's data at 0 to 0xFFFF), read
        by the driver: Linux's ``amdxdna`` out of tree only (else NotImplementedError)."""
        return self._prog.context.read_aie_reg(col, row, address) & 0xFFFFFFFF

    def _failed(self, e: DispatchError, transaction: Transaction, queued: bool) -> None:
        """A dispatch failed: the array's state is unknown from here on (``stale``), and e's notes say where the
        firmware was, in the transaction or in the prologue queued ahead of it (``queued``: either may have failed), and
        a hang's array state (``coredump``)."""
        self.stale = True
        if queued:
            self._note(e, self._prologue, what=f"the prologue's transaction ({self._prologue_of}), queued ahead of it")
        self._note(e, transaction)
        coredump.annotate(e, self.designs)

    def _note(self, e: DispatchError, transaction: Transaction, *, what: str = "a transaction") -> None:
        """Add where the firmware was to a DispatchError (``txn.hang_note``): in the transaction ``transaction`` (a
        step's, or the prologue's). Never raises: a note failing would mask the error."""
        try:
            e.add_note(txn.hang_note(transaction.words, e.health, what=what))
        except Exception as note_error:  # noqa: BLE001 (the dispatch's error is the one to see)
            e.add_note(f"(no transaction position: {note_error!r})")


_SPARE: list[Callable[[], bool]] = []  # (``heap_spare``)


def heap_spare(release: Callable[[], bool]) -> None:
    """Name instruction buffers the process gives up before any kept transaction where one does not fit (a device heap
    that cannot grow, Linux before 7.2: one heap of 64 MB per process; or is at its maximum; XRT's buffers in it):
    ``release()`` frees them and returns whether it freed anything (buffers that cost little to have again: the
    Library programs' pieces)."""
    _SPARE.append(release)


def _reclaim() -> bool:
    """(``_native.set_heap_reclaim``: an instruction buffer, or a hardware context's command buffers, does not fit)
    Free one thing the process can have again: what ``heap_spare`` named, else the least recently used of all kept
    transactions (``Transactions``); whether it freed anything (called again while the buffer does not fit)."""
    if any(release() for release in _SPARE):
        return True
    kept = [(use, t) for t in Transactions.all if (use := t.oldest()) is not None]
    if not kept:
        return False
    min(kept, key=lambda u: u[0])[1].drop()
    return True


_native.set_heap_reclaim(_reclaim)


class Transactions:
    """What an owner keeps to run again, by key (a model's steps: per kind of step the object that holds its
    ``Transaction`` and what patches it): each transaction lies in a separate device-heap buffer, and a model's
    kinds of steps together take tens to hundreds of MB (Qwen4 with its DFlash2 drafter: 154 of 2.1 MB, by S, the
    sub-steps, block ends, QSA's pooled keys). Where the device heap is full and cannot grow (or XRT has no room), the
    process gives them up one by one, the least recently used of all owners' first (``_reclaim``): a key that is no
    longer here is built again by its owner; with ``release`` (a key's transactions), the key stays, its transactions'
    buffers released (``Transaction.release``): a decode step's words cost ~0.1 ms a run to copy into the stream buffer
    (1.85 MB), against 10 ms and more to build again. Reading a key marks it used. A key kept with ``heap`` False
    (``keep``: its transactions ``Streamed``; or released) holds no heap: a full heap never gives it up, and without
    ``release`` the owner keeps at most ``HOST_KEYS`` of them, giving up the least recently used beyond (host memory: a
    DiT program's words are tens of MB)."""

    all: ClassVar[weakref.WeakSet[Transactions]] = weakref.WeakSet()
    _uses: ClassVar[Iterator[int]] = itertools.count()
    HOST_KEYS = 4

    def __init__(self, release: Callable[[Any], list[Transaction]] | None = None) -> None:
        # (key -> its last use, the object, whether it holds device heap; the least recent first)
        self._kept: dict[Hashable, tuple[int, Any, bool]] = {}
        self._release = release
        Transactions.all.add(self)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._kept

    def __len__(self) -> int:
        return len(self._kept)

    def __iter__(self) -> Iterator[Hashable]:
        return iter(list(self._kept))

    def __getitem__(self, key: Hashable) -> Any:
        _, value, heap = self._kept.pop(key)
        self._kept[key] = (next(self._uses), value, heap)
        return value

    def __setitem__(self, key: Hashable, value: Any) -> None:
        self.keep(key, value)

    def keep(self, key: Hashable, value: Any, *, heap: bool = True) -> None:
        """``self[key] = value``; ``heap`` False: value's transactions are ``Streamed`` (class docstring)."""
        self._kept.pop(key, None)
        self._kept[key] = (next(self._uses), value, heap)
        if self._release is not None:
            return
        host = [k for k, (_, _, h) in self._kept.items() if not h]
        for k in host[:max(0, len(host) - self.HOST_KEYS)]:
            del self._kept[k]

    def held(self) -> int:
        """Its keys that hold device heap."""
        return sum(heap for _, _, heap in self._kept.values())

    def oldest(self) -> int | None:
        """The last use of the key ``drop`` would give up (None: none)."""
        k = self._next()
        return None if k is None else self._kept[k][0]

    def _next(self) -> Hashable | None:
        """Its least recently used key that holds device heap (``held``); with ``release``, of those whose transactions
        no device runs (``Transaction.running``)."""
        for k, (_, value, heap) in self._kept.items():
            if heap and (self._release is None or not any(t.running for t in self._release(value))):
                return k
        return None

    def drop(self) -> None:
        """Give up the key ``oldest`` names, or with ``release`` release its transactions and keep it."""
        k = self._next()
        if self._release is None:
            del self._kept[k]
            return
        use, value, _ = self._kept[k]
        for t in self._release(value):
            t.release()
        self._kept[k] = (use, value, False)

    def clear(self) -> None:
        """Give up every key (what they hold is stale: images it addresses moved)."""
        self._kept.clear()


class Transaction:
    """A transaction in a dedicated instruction buffer: ``words`` is the buffer's uint32 view
    (rewrite BD words there, then ``flush``); ``durations``: its last dispatches' (s). Released (``release``: for room
    in the device heap), its words stay on the host, copied into the device's stream buffer at each run as a
    ``Streamed``'s (``buffer`` None). ``made``: the process's count of them (a time during which one was made is not its
    dispatches' alone: ``models.speculative``)."""

    made: ClassVar[int] = 0

    def __init__(self, dev: OverlayDevice, words: np.ndarray):
        Transaction.made += 1
        txn.verify_if_enabled(words, queues=False)
        self.dev = dev
        self.buffer: Buffer | None = dev.device.alloc_insts_buffer(words.nbytes)
        self.words = self.buffer.map().view(np.uint32)[:words.size]
        self.words[:] = words
        self.durations: collections.deque[float] = collections.deque(maxlen=8)
        self.flush()

    @property
    def running(self) -> bool:
        """Whether its device runs it (``OverlayDevice.submit``)."""
        return self.dev._submitted is not None and self.dev._submitted[0] is self

    def release(self) -> None:
        """Give the instruction buffer back, the words kept on the host (not while it runs: ``running``)."""
        assert not self.running
        self.words = np.array(self.words)
        self.buffer = None

    def spin_after_us(self) -> int:
        """When a dispatch starts to poll for its end (``irq_cpu``): SPIN_MARGIN_US before its shortest recent
        duration (-1: no spin, before it ran or without the interrupts' CPU)."""
        if not self.durations or irq_cpu() < 0:
            return -1
        return max(0, int(min(self.durations) * 1e6) - SPIN_MARGIN_US)

    def flush(self) -> None:
        if self.buffer is not None:
            self.buffer.sync_to_device(self.words.nbytes, 0)

    def flush_lines(self, lines: np.ndarray) -> None:
        """Flush the lines (byte offsets, int64, no repeats) that a step patched: a step's control code is megabytes."""
        if self.buffer is not None:
            self.buffer.sync_lines(lines)


class Streamed:
    """A transaction's words on the host, where the device heap had no room for a buffer of its own
    (``OverlayDevice.transaction``): each run copies them into the device's stream buffer (``_staged``: ~2 ms for a
    DiT dispatch of 15 MB, the dispatch ~0.5 s). ``durations`` and ``spin_after_us`` as ``Transaction``'s."""

    def __init__(self, words: np.ndarray):
        txn.verify_if_enabled(words, queues=False)
        self.words = np.array(words, np.uint32)  # (a copy: words may be a view of a buffer about to be freed)
        self.durations: collections.deque[float] = collections.deque(maxlen=8)

    spin_after_us = Transaction.spin_after_us


def streamed(trs: list[Transaction | Streamed]) -> tuple[list[Transaction | Streamed], bool]:
    """A program's transactions (dispatches run one after the other) all ``Streamed`` if any is (their buffers given
    back: the heap's room for the stream buffer), and whether they hold device heap (``Transactions.keep``)."""
    if not any(isinstance(t, Streamed) for t in trs):
        return trs, True
    return [t if isinstance(t, Streamed) else Streamed(t.words) for t in trs], False


class WeightBuffer:
    """A weight image's buffer (``alloc_weights``), allocated and packed in a thread from construction on: an app starts
    it first and hands it to its overlay (``weights=``); its tokenizer, prompt, designs and the overlay's other buffers
    meanwhile (the allocation and the C++ packer release the GIL). ``image``: an ``decode.image.TileImage``.
    The packer runs on 3/4 of the physical cores: the 27B's pack still ends before the app's main thread, which all 16
    slow down by ~0.1 s.

    ``deferred``: the free memory holds the image but not the image and a model's cold builds beside it
    (``admission.LOAD_BUILDS``): the thread starts at ``start`` (or ``buffer``, ``wait``), which the model calls
    once its designs are built (``models.overlay_model``'s ``_open``)."""

    def __init__(self, image: TileImage):
        self.image = image
        threads = max(1, (os.cpu_count() or 2) * 3 // 8)
        free = portable.available_memory()
        self.deferred = free is not None and free < image.nbytes + admission.LOAD_BUILDS
        self._allocated = threading.Event()
        self._out: list = []
        self._thread = threading.Thread(target=self._run, args=(threads,), name="weights", daemon=True)
        self._lock = threading.Lock()
        self._started = False
        if not self.deferred:
            self.start()

    def start(self) -> None:
        """Start the thread (once)."""
        with self._lock:
            if not self._started:
                self._started = True
                self._thread.start()

    def _run(self, threads: int) -> None:
        try:
            planning.no_device()  # (planning mode: PlanStop, raised by buffer() and wait())
            dev = Device()
            buf = alloc_weights(dev, self.image.nbytes)
            self._out = [dev, buf]
            self._allocated.set()
            self.image.pack(buf.map(), threads=threads)  # (straight into DRAM: no flush)
        except BaseException as e:  # noqa: BLE001 (raised by buffer() and wait())
            self._out = [e]
            self._allocated.set()

    def buffer(self) -> tuple[Device, Buffer]:
        """(the device, the buffer) once allocated (its packing may still run: ``wait``)."""
        self.start()
        self._allocated.wait()
        if isinstance(self._out[0], BaseException):
            raise self._out[0]
        return self._out[0], self._out[1]

    def wait(self) -> None:
        """Until the image is packed."""
        self.start()
        self._thread.join()
        if isinstance(self._out[0], BaseException):
            raise self._out[0]

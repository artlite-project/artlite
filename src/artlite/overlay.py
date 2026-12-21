"""Host-side runtime of the overlays, the designs that run on host-built transactions (``artlite.txn``): the decode
overlay (``decode.design`` and its models'), the vision overlay (``vision.design``).

``Sequence`` turns a list of DMA transfers (fills of a column's input streams, drains of its output streams) into
the transaction of a dispatch; ``sync`` closes a group of transfers that must complete before the next group is
issued (an output that the next phase reads back from DDR); the rules a transaction keeps are in the ``npu-overlay``
skill. ``OverlayDevice`` owns the compiled design's hardware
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
packet-switched channel), and checks with ``check_endpoints`` that aiecc gave each stream the channel it names.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import itertools
import os
import threading
import time
import weakref
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from typing import Any, ClassVar, Protocol

import numpy as np

from . import _native, backend, coredump, parallel_compile, portable, settings, txn
from ._native import Buffer, Device, DispatchError, HeapFullError

SPIN_MARGIN_US = 1000  # a transaction's spin starts this long before its shortest recent duration
# A device's dispatches this far apart: the NPU may have been powered down in between (the driver suspends it 5 s after
# its last job, Linux's ``power/autosuspend_delay_ms``; Windows gates the array after ~4.5 s; a sleep of the whole
# system), and with it the array's memories (``OverlayDevice.set_prologue``). Well under those: a prologue on an array
# that kept its state takes 0.3 ms.
IDLE_S = 1.0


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


@contextlib.contextmanager
def npu_turn() -> Iterator[None]:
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

    def compile(self, device: object = None) -> object: ...

    def check_endpoints(self, insts: np.ndarray) -> None: ...


class CutHost(Protocol):
    """The host's work at the cuts of a transaction in parts (``txn.Txn.cut``; ``OverlayDevice.cuts``): ``begin``
    before its first part is dispatched, ``cut(k)`` before part k + 1 is (part k runs meanwhile: a part queued behind
    it once ``cut`` returns; ``moe.pool.Cuts``)."""

    def begin(self) -> None: ...

    def cut(self, k: int) -> None: ...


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
        self._bd_count: dict[str, int] = getattr(op, "BD_COUNT", {})
        self._packet: dict[str, int] = getattr(op, "PACKET", {})
        self._next_bd: dict[tuple[int, str], int] = {}
        self._controlled: set[tuple[int, int, int]] = set()
        # per channel the push ops not waited for (None: a task the array pushed)
        self._queued: dict[tuple[int, str], list[int | None]] = {}
        self._array_tasks = False  # (``device_task`` was used: the words do not show those tasks' retirement)
        self._mem_ctl: set[tuple[int, int, int]] = set()  # (memtile tasks: ``mem_task``)
        self._mem_queued: dict[tuple[int, int, int], list[int]] = {}
        self._mem_next: dict[tuple[int, int, int], int] = {}

    def _controller(self, col: int, direction: int, channel: int) -> None:
        if (col, direction, channel) not in self._controlled:
            self.txn.token_controller(col, direction, channel)
            self._controlled.add((col, direction, channel))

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
        key = (col, stream)
        self._controller(col, direction, channel)
        n_bd = self._bd_count.get(stream, txn.QUEUE_DEPTH)
        q = self._queued.setdefault(key, [])
        if len(q) >= txn.QUEUE_DEPTH or n_bd < txn.QUEUE_DEPTH and sum(e is not None for e in q) >= n_bd:
            self._room(stream, col, lambda q: len(q) < txn.QUEUE_DEPTH and sum(e is not None for e in q) < n_bd)
        k = self._next_bd.get(key, 0)
        self._next_bd[key] = k + 1
        bd = self.op.BD_BASE[stream] + k % n_bd
        at = self.txn.shim_bd(col, bd, address=address, nbytes=nbytes, dims=dims, iteration=iteration, packet=packet,
                              acquire=acquire, release=release)
        q.append(self.txn.n_ops)
        self.txn.shim_push(col, direction, channel, bd, repeat=repeat)
        return at

    def _room(self, stream: str, col: int, ok: Callable[[list[int | None]], bool]) -> None:
        """Wait for a column's oldest tasks of a stream until its queue is ``ok``: where the queue holds host tasks
        alone, a poll of the channel's status until all but its newest 2 are complete (``txn.QUEUE_POLL``: ~0.1 us of
        the firmware's, and it frees 2 tasks); else (the array's tasks reach the queue when the array pushes them, which
        its status shows and the words do not) a token on the oldest host task and a wait for it (~0.36 us), which
        retires the array's tasks before it too."""
        direction, channel = self.op.ENDPOINTS[stream]
        queued = self._queued.setdefault((col, stream), [])
        while not ok(queued):
            if None not in queued:
                keep = next(k for k in (2, 1, 0) if ok(queued[len(queued) - k:]))
                self.txn.maskpoll32(txn.tile_address(col, 0, txn.QUEUE_STATUS[direction][channel]), 0,
                                    txn.QUEUE_POLL[keep])
                del queued[:len(queued) - keep]
                continue
            i = next(i for i, e in enumerate(queued) if e is not None)  # (the array's tasks carry no token)
            self.txn.set_token(queued[i])
            del queued[:i + 1]
            self.txn.sync(col=col, direction=direction, channel=channel)

    def mem_task(self, col: int, direction: int, channel: int, bds: tuple[int, ...], words: list[int],
                 repeat: int = 1) -> int:
        """A memtile task: its BD's words (``txn.mem_bd_words``) written at the next BD of ``bds`` (a pool the design
        leaves the channel: a BD is rewritten once the task that last ran it completed, so a channel queues at most as
        many tasks as its pool has BDs), pushed on the channel ``repeat`` times. Returns the push's operation number."""
        key = (col, direction, channel)
        if key not in self._mem_ctl:
            self.txn.mem_token_controller(col, direction, channel)
            self._mem_ctl.add(key)
        q = self._mem_queued.setdefault(key, [])
        while len(q) >= min(txn.QUEUE_DEPTH, len(bds)):
            self.txn.set_token(q.pop(0))
            self.txn.sync(col=col, direction=direction, channel=channel, row=1)
        k = self._mem_next.get(key, 0)
        self._mem_next[key] = k + 1
        bd = bds[k % len(bds)]
        self.txn.mem_bd(col, bd, words)
        push = self.txn.mem_push(col, direction, channel, bd, repeat=repeat)
        q.append(push)
        return push

    def mem_sync(self, col: int, direction: int, channel: int) -> None:
        """Wait for the memtile channel's tasks so far (``mem_task``: a token on its last one)."""
        q = self._mem_queued.get((col, direction, channel))
        if q:
            self.txn.set_token(q[-1])
            q.clear()
            self.txn.sync(col=col, direction=direction, channel=channel, row=1)

    def _retire_mem(self) -> None:
        """Wait for every queued memtile task (a token on each channel's last one)."""
        for col, direction, channel in list(self._mem_queued):
            self.mem_sync(col, direction, channel)

    def device_task(self, stream: str, col: int) -> None:
        """A task of the stream that the array pushes (into the column's queue, without a token) after the transfers
        issued so far; the queue keeps a slot for it."""
        self._room(stream, col, lambda q: len(q) < txn.QUEUE_DEPTH)
        self._queued.setdefault((col, stream), []).append(None)
        self._array_tasks = True

    def array_tasks(self, stream: str, col: int) -> int:
        """The array's tasks of a column's stream not known complete (``device_task``, ``device_done``): a wait for a
        later host task retires them."""
        return self._queued.get((col, stream), []).count(None)

    def device_done(self, stream: str, col: int) -> None:
        """The array's tasks of the column's stream are complete (a sync waited for outputs that consumed them), and so
        are the tasks queued before them: no wait for those."""
        q = self._queued.get((col, stream), [])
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

    def wait_fills(self, stream: str, cols: tuple[int, ...]) -> None:
        """Wait for the columns' fills of a stream (a fill of another column may follow them into its memtile:
        a packet-switched stream's sources keep no order between them)."""
        self._retire([stream], cols)

    def sync(self, fills: bool = False) -> None:
        """Wait for the drains issued so far (a channel's last drain carries the token), and with ``fills`` for the
        fills: the transaction's end. The fills issued before are complete after the drains as well: their data
        produced these outputs."""
        drains = [s for s, (d, _) in self.op.ENDPOINTS.items() if d == txn.S2MM]
        fill_streams = [s for s, (d, _) in self.op.ENDPOINTS.items() if d == txn.MM2S and s not in self.inputs]
        self._retire([*self.inputs, *drains, *(fill_streams if fills else [])])
        if fills:
            self._retire_mem()

    def cut(self) -> None:
        """End a part of the transaction (``txn.Txn.cut``): every task queued so far waited for (``sync(fills=True)``);
        the next part runs as a dispatch of its own, so it writes its token controllers again. Cut where nothing is on
        its way to the cores (after a sync on the drains of what the fills fed): in the clock-gated power modes a
        dispatch's end loses or repeats words still on their way from a shim (the aie2p-coding skill), and an MoE step
        cut while sdown's data was on its way rounded some values differently in every mode (``moe.steps``)."""
        self.sync(fills=True)
        self.txn.cut()
        self._controlled.clear()
        self._mem_ctl.clear()

    def words(self) -> np.ndarray:
        assert not any(self._queued.values()) and not any(self._mem_queued.values()), \
            "tasks whose tokens are not waited for (sync(fills=True))"
        words = self.txn.words()
        # the queue model sees only the host's tasks: the array's own (``device_task``) retire without a trace
        txn.verify_if_enabled(words, queues=not self._array_tasks)
        return words


class OverlayDevice:
    """The compiled decode design on the NPU and its host buffers."""

    _last_prog: ClassVar[object] = None  # (the hardware context of this process's last overlay dispatch: ``set_prologue``)
    after: Callable[[], None] | None = None  # (run after each dispatch that ended: ``decode.pages``' ARTLITE_PAGE_CHECK)
    # (the host's work at a transaction's cuts, ``txn.Txn.cut``: ``CutHost``; None: every part queued at ``submit``)
    cuts: CutHost | None = None

    def __init__(self, op: OverlayOperator, *, device: object = None):
        """device: an ``artlite.Device`` to share (buffers of both designs, one per hardware context). An op that
        another OverlayDevice attached keeps its program: the devices' dispatches share its hardware context (a
        second context of the same design would make every switch between them a reconfiguration)."""
        self.op = op
        if op._program is None or device is not None and getattr(op._program, "_device", None) is not device:
            op.compile(device=device)
        prog = op._program
        prog._ensure_loaded()
        op.check_endpoints(np.fromfile(prog.insts_path, np.uint32))
        self.device, self._prog = prog._device, prog
        if backend.ADDRESSES_NEED_CONTEXT:
            prog._kernel()
        self.buffers: dict[str, object] = {}
        # (names that stand for other buffers: a model's selected sequence's, ``decode.model.ModelOverlay.select``)
        self.alias: dict[str, str] = {}
        # (``submit``: the running one, its start, whether the prologue was queued ahead of it)
        self._submitted: tuple[Transaction | Streamed, float, bool] | None = None
        self._rest: tuple[Buffer | None, tuple[tuple[int, int], ...]] = (None, ())  # (``cuts``: the parts left)
        self._prologue: Transaction | None = None
        self._stream: Buffer | None = None  # (the instruction buffer ``Streamed`` transactions run from: ``_staged``)
        # (what the devices of one hardware context share: ``stale``)
        self._shared: dict[str, bool] = vars(prog).setdefault("_overlay_shared", {"stale": False})
        self._turns = -1  # (``turn_foreign`` at the last dispatch)
        self._last = -IDLE_S  # (``portable.uptime`` at the last dispatch's end)
        self.pages: tuple[coredump.Pages, ...] = ()  # (``watch_pages``)

    @property
    def stale(self) -> bool:
        """Whether the array may have lost the design's state since its prologue last ran (``set_prologue``): of the
        hardware context, so of every device on it (a model's overlay and its drafter's: either one's prologue brings
        the state back for both, and whoever ran another context marks one of them)."""
        return self._shared["stale"]

    @stale.setter
    def stale(self, value: bool) -> None:
        self._shared["stale"] = value

    def set_prologue(self, words: np.ndarray) -> None:
        """A transaction run before the next dispatch whenever the array may have lost the state the design keeps on it
        beyond its configuration (code pages' stores: ``paging.Store``): another hardware context ran on the device, of
        this process (another overlay device's: noticed, ``_last_prog``; any other's: its owner then sets ``stale``) or
        of another (the NPU's turn says so: ``npu_turn``; another program's: ``portable.FOREIGN_CONTEXTS``), a dispatch
        failed (the driver's recovery resets the context), or the device's last dispatch ended ``IDLE_S`` ago (the NPU
        powered down since: the context comes back with its configuration alone). It is queued ahead of the dispatch,
        with no wait between them. Stale from here on."""
        self._prologue = Transaction(self, words)
        self.stale = True

    def watch_pages(self, pagers: Iterable[Any]) -> None:
        """The code pages the design's cores load (``paging.Pager``s): a hang's report names the page each core runs
        (``coredump``; a long dispatch's wait reads their state words)."""
        self.pages = tuple(coredump.Pages.of(pg) for pg in pagers)
        self._prog.watch((c, r, p.state) for p in self.pages for c, r in p.cores)

    def designs(self) -> list[coredump.Design]:
        """What a hang's report names addresses by (``coredump.annotate``)."""
        return [coredump.Design(os.path.dirname(self._prog.insts_path), pages=self.pages)]

    def open(self) -> None:
        """The hardware context now (else at the first dispatch): before a timed dispatch, as the first context of a
        process wakes the NPU (~40 ms)."""
        self._prog._kernel()

    def _fresh(self, kernel: Any, bufs: list[object]) -> bool:
        """Queue the prologue (in the NPU's turn, before a dispatch) when the array may have lost the design's state
        (``set_prologue``); returns whether it did. After an idle gap, all of its wake dispatches but the last run
        first, blocking (``portable.WAKE_DISPATCHES``)."""
        turns, seen = _native.turn_foreign(), self._turns
        other = OverlayDevice._last_prog not in (None, self._prog)
        OverlayDevice._last_prog, self._turns = self._prog, turns
        if self._prologue is None:
            return False
        idle = portable.uptime() - self._last >= IDLE_S
        if not (self.stale or idle or turns != seen or other or portable.FOREIGN_CONTEXTS):
            return False
        self.stale = True  # (until it is queued)
        try:
            for _ in range(portable.WAKE_DISPATCHES - 1 if idle else 0):
                kernel.dispatch(self._prologue.buffer, bufs)
        except DispatchError as e:
            self._note(e, self._prologue, what="the prologue's transaction (code pages)")
            coredump.annotate(e, self.designs)
            raise
        kernel.dispatch_async(self._prologue.buffer, bufs)
        self.stale = False
        return True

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
        buffer allocated alone lies in a shared 1 GB region that is pinned whole, or in a dedicated one from 256 MB on."""
        new = {name: n for name, n in sizes.items() if name not in self.buffers}
        assert all(n % 4 == 0 for n in new.values()), new
        assert all(self.buffers[name].size >= n for name, n in sizes.items() if name not in new), sizes
        self.buffers |= zip(new, self.device.alloc_host_buffers(list(new.values())))

    def adopt(self, name: str, buffer: object) -> np.ndarray:
        """A buffer allocated elsewhere on this device (e.g. in a thread); returns its uint8 view."""
        assert name not in self.buffers, name
        self.buffers[name] = buffer
        return buffer.map()

    def named(self, name: str) -> object:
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
        return txn.device_address(self.buffers[name] if own else self.named(name), offset, self._prog._ctx)

    def dispatch(self, transaction: Transaction) -> None:
        """Run a transaction; blocking. The DispatchError of a transaction the driver's hang detection stopped names
        the operations where the firmware was."""
        if getattr(transaction, "parts", ()):  # (its parts: ``submit``, ``wait``)
            self.submit(transaction)
            self.wait()
            return
        with npu_turn():
            kernel, bufs = self._prog._kernel(), list(self.buffers.values())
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
            kernel, bufs = self._prog._kernel(), list(self.buffers.values())
            queued = self._fresh(kernel, bufs)
            buffer, nbytes = self._staged(transaction)
            t0 = time.perf_counter()
            parts = getattr(transaction, "parts", ())
            if not parts:
                kernel.dispatch_async(buffer, bufs, instr_bytes=nbytes)
            else:  # (``cuts``: the first part, the rest in ``wait``, each after the host's work at its cut, this
                # process's turn held until the last one is queued: no other process's dispatch between them)
                first = 1 if self.cuts is not None else len(parts)
                if first < len(parts):
                    self.cuts.begin()
                for at, n in parts[:first]:
                    kernel.dispatch_async(buffer, bufs, instr_bytes=n, instr_offset=at)
                if first < len(parts):
                    _native.turn_enter()  # (given back in ``wait``)
                self._rest = (buffer, parts[first:])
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
        transaction, t0, queued = self._submitted
        self._submitted = None
        try:
            spin = transaction.spin_after_us()
            buffer, rest = self._rest
            self._rest = (None, ())
            if rest:  # (``cuts``: part k + 1 queued behind the running part k once the host's work at cut k is done)
                spin = 0
                kernel, bufs = self._prog._kernel(), list(self.buffers.values())
                try:
                    ev = None
                    if getattr(self.cuts, "_les_diag", False):
                        ev = self.cuts._les_event
                        ev("step_begin", parts=len(rest) + 1)
                    serial = settings.LES_SERIAL.get()
                    for k, (at, n) in enumerate(rest):
                        if ev is not None:
                            ev("cut_begin", k=k)
                        self.cuts.cut(k)
                        if ev is not None:
                            ev("cut_end", k=k)
                        queued |= self._fresh(kernel, bufs)  # (Windows' other contexts: the prologue before each part)
                        kernel.dispatch_async(buffer, bufs, instr_bytes=n, instr_offset=at)
                        if ev is not None:
                            ev("dispatch", k=k, n=n)
                        if serial:  # (diagnosis: each part's own NPU time, serialized)
                            t0 = time.perf_counter()
                            kernel.dispatch_wait(5000)
                            ev("part_wait", k=k, s=time.perf_counter() - t0)
                except BaseException:  # (a step left halfway: its dispatched parts end, the array's state is unknown)
                    self.stale = True
                    with contextlib.suppress(DispatchError):
                        kernel.dispatch_wait()
                    raise
                finally:
                    _native.turn_leave()
            if getattr(self.cuts, "_les_diag", False):
                self.cuts._les_event("final_wait_begin")
            t_fw = time.perf_counter()
            self._prog._kernel().dispatch_wait(spin_after_us=spin, spin_cpu=irq_cpu())
            if getattr(self.cuts, "_les_diag", False):
                self.cuts._les_event("final_wait_end", s=time.perf_counter() - t_fw)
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
        return self._prog._ctx.read_aie_reg(col, row, address) & 0xFFFFFFFF

    def _failed(self, e: DispatchError, transaction: Transaction, queued: bool) -> None:
        """A dispatch failed: the array's state is unknown from here on (``stale``), and e's notes say where the
        firmware was, in the transaction or in the prologue queued ahead of it (``queued``: either may have failed), and
        a hang's array state (``coredump``)."""
        self.stale = True
        if queued:
            self._note(e, self._prologue, what="the prologue's transaction (code pages), queued ahead of it")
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
    kinds of steps together take tens to hundreds of MB (Qwen3.6 35B-A3B with its drafter: 52 of 0.9 MB; Qwen4: 154 of
    1.5 - 1.9 MB, its drafter's 72 of 0.05: S, the sub-steps, block ends, QSA's pools, two buffers ahead). Where the
    device heap is full and cannot grow (or XRT has no room), the process gives them up one by one, the least recently
    used of all owners' first (``_reclaim``): a key that is no longer here is built again by its owner; with
    ``release`` (a key's transactions), the key stays, its transactions' buffers released (``Transaction.release``): a
    decode step's words cost ~0.1 ms a run to copy into the stream buffer (1.85 MB), against tens of ms to build
    again (on one heap of 64 MB, Qwen4's decode with drafts at half its speed). Reading a key marks it used. A key
    kept with ``heap`` False (``keep``: its transactions ``Streamed``; or released) holds no heap: a full heap never
    gives it up, and without ``release`` the owner keeps at most ``HOST_KEYS`` of them, giving up the least recently
    used beyond (host memory: a DiT program's words are tens of MB)."""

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


def _parts(words: np.ndarray) -> tuple[tuple[int, int], ...]:
    """(byte offset, bytes) of each part of a transaction in parts (``txn.Txn.cut``); () for one never cut."""
    try:
        ps = txn.parts(words)
    except (ValueError, IndexError):  # (a control program that is no host-built transaction: one dispatch)
        return ()
    return tuple((4 * at, 4 * n) for at, n in ps) if len(ps) > 1 else ()


class Transaction:
    """A transaction in a dedicated instruction buffer: ``words`` is the buffer's uint32 view
    (rewrite BD words there, then ``flush``); ``durations``: its last dispatches' (s). Released (``release``: for room
    in the device heap), its words stay on the host, copied into the device's stream buffer at each run as a
    ``Streamed``'s (``buffer`` None)."""

    def __init__(self, dev: OverlayDevice, words: np.ndarray):
        txn.verify_if_enabled(words, queues=False)
        self.parts = _parts(words)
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
        self.parts = _parts(self.words)
        self.durations: collections.deque[float] = collections.deque(maxlen=8)

    spin_after_us = Transaction.spin_after_us


def streamed(trs: list[Transaction | Streamed]) -> tuple[list[Transaction | Streamed], bool]:
    """A program's transactions (dispatches run one after the other) all ``Streamed`` if any is (their buffers given
    back: the heap's room for the stream buffer), and whether they hold device heap (``Transactions.keep``)."""
    if not any(isinstance(t, Streamed) for t in trs):
        return trs, True
    return [t if isinstance(t, Streamed) else Streamed(t.words) for t in trs], False


class WeightBuffer:
    """A weight image's buffer (a user-memory BO, ``Device.alloc_user_buffer``), allocated and packed in a thread from
    construction on: an app starts it first and hands it to its overlay (``weights=``); its tokenizer, prompt, designs
    and the overlay's other buffers meanwhile (the allocation and the C++ packer release the GIL). ``image``: an
    ``decode.image.TileImage``.
    ``threads``: the packer's (default: 3/4 of the physical cores: the 27B's pack still ends before the app's main
    thread, which all 16 slow down by ~0.1 s).

    ``deferred``: the free memory holds the image but not the image and a model's cold builds beside it
    (``parallel_compile.LOAD_BUILDS``): the thread starts at ``start`` (or ``buffer``, ``wait``), which the model calls
    once its designs are built (``models.overlay_model``'s ``_open``)."""

    def __init__(self, image: object, *, threads: int = 0):
        self.image = image
        threads = threads or max(1, (os.cpu_count() or 2) * 3 // 8)
        free = portable.available_memory()
        self.deferred = free is not None and free < image.nbytes + parallel_compile.LOAD_BUILDS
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
            parallel_compile.no_device()  # (planning mode: PlanStop, raised by buffer() and wait())
            dev = Device()
            buf = dev.alloc_user_buffer(self.image.nbytes)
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

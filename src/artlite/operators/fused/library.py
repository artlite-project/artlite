"""``Library``: operators compiled into one ELF, each once, as a library of blocks: never dispatched whole, it runs
programs assembled on the host (``program.Assembler``), each item an operator with its arguments at any device
addresses (``items``), in pieces of one hardware context (``run``).

Every argument of an operator gets a separate slot in the ELF's scratch (a BD's address tells its argument); no data BOs
are allocated: the items address the caller's buffers.
"""

import bisect
import contextlib
import itertools
import threading
import time
import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import Any, NamedTuple, Protocol

import numpy as np

from ... import _native, coredump, portable, txn
from ...elf_parser import ParsedElf
from ...overlay import SPIN_MARGIN_US, heap_spare, irq_cpu, npu_turn
from .. import neighbour_locks
from ..base import ArtcOperator
from . import ctrlpkt
from .elf import FusedElf
from .layout import Runlist, distinct, name_step, parse_name
from .program import PIECE_BYTES, Assembler, Item


class _Flight(NamedTuple):
    """A piece dispatched: its start on the NPU, and what maps the operation index of a hang to its item: the program's
    items, the indices of the piece's first and end, ``Assembler.item_ops`` (None: not known)."""

    start: float
    items: Sequence[Item]
    first: int
    end: int
    item_ops: list[int] | None


class _Piece(NamedTuple):
    """An assembled piece of a program: its items (the list it was assembled from), its control code, the PDI parity
    after it, the operation count through the end of each of its items (``Assembler.item_ops``) and the words of the
    core parameter values the host writes, with their scratchpad slots (``Assembler.params``)."""

    items: Sequence[Item]
    code: np.ndarray
    parity: int
    item_ops: list[int]
    params: np.ndarray = np.zeros((0, 2), np.int64)


class PieceCache:
    """The assembled pieces of the programs a Library runs again, and the shortest seen duration of each. A program's
    items are a list the caller keeps (e.g. ChunkPrefill's per chunk size): an entry is of that list object, found by
    its ``id`` and confirmed by identity (an entry keeps its list alive, so its id is not reused while it is held)."""

    ENDS_KEPT = 4096  # (durations kept)

    def __init__(self, limit: int):
        """``limit``: bytes of pieces kept (all dropped when they would exceed it)."""
        self.limit = limit
        self._pieces: dict[tuple[int, int, int, int], _Piece] = {}
        self._bytes = 0
        self._ends: dict[tuple[int, int, int], tuple[Sequence[Item], float]] = {}

    def get(self, items: Sequence[Item], a: int, b: int, parity: int) -> _Piece | None:
        """The piece of ``items[a:b]`` assembled from PDI parity ``parity``."""
        hit = self._pieces.get((id(items), a, b, parity))
        return hit if hit is not None and hit.items is items else None

    def put(self, a: int, b: int, parity: int, piece: _Piece) -> None:
        """Keep the piece of ``piece.items[a:b]`` assembled from ``parity``."""
        if self._bytes + piece.code.nbytes > self.limit:
            self.clear()
        self._pieces[(id(piece.items), a, b, parity)] = piece
        self._bytes += piece.code.nbytes

    def clear(self) -> None:
        self._pieces.clear()
        self._bytes = 0

    @property
    def room(self) -> int:
        """Bytes of pieces it keeps before it drops them all."""
        return self.limit - self._bytes

    def end(self, items: Sequence[Item], a: int, b: int) -> float | None:
        """The shortest seen duration (s) of the piece ``items[a:b]``."""
        hit = self._ends.get((id(items), a, b))
        return hit[1] if hit is not None and hit[0] is items else None

    def note_end(self, items: Sequence[Item], a: int, b: int, seconds: float) -> None:
        if len(self._ends) >= self.ENDS_KEPT:
            self._ends.clear()
        old = self.end(items, a, b)
        self._ends[(id(items), a, b)] = (items, seconds if old is None else min(seconds, old))


class Pieces:
    """The instruction BOs of the process's Library programs: two (piece k + 1 assembled while k runs), one pair for
    every Library (one runs at a time: ``lock``), allocated by a run. A piece takes PIECE_BYTES where the device heap
    holds both and RESERVE besides (allocations after them: a vision encoder's PDIs), the heap grown if it must; a heap
    that cannot grow (Linux before 7.2: one 64 MB heap per process) gets pieces of what it has left but RESERVE, in
    whole MB, at least MIN_BYTES: a smaller piece only adds dispatches (a gap of tens of us each). A pair that does not
    fit (a fragmented heap; XRT's, whose room the process cannot see) is tried 2 MB smaller, down to MIN_BYTES. An
    allocation that does not fit such a heap frees the pair between runs (``release``: the first thing the process
    spares, ``overlay.heap_spare``), and the next run takes what is left then (MIN_BYTES each from a heap that kept
    transactions fill: the least recently used of those go, ``overlay.Transactions``)."""

    RESERVE = 8 << 20
    MIN_BYTES = 4 << 20

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.bos: list = []
        self.nbytes = 0
        # (per BO, the program a Library left there for a run again: (weakref to the Library, its key, bytes, parity
        # after it))
        self.held: list[tuple | None] = [None, None]

    def ensure(self, device: Any) -> int:
        """The pair on ``device`` (allocated at the first call); returns a piece's bytes."""
        if self.bos:
            return self.nbytes
        nbytes = PIECE_BYTES
        if device.heap_free() < 2 * PIECE_BYTES + self.RESERVE and not device.grow_heap() and device.heap_fixed:
            nbytes = min(PIECE_BYTES, max(self.MIN_BYTES, (device.heap_free() - self.RESERVE) // 2 >> 20 << 20))
        while True:
            try:
                self.bos = [device.alloc_insts_buffer(nbytes) for _ in range(2)]
                break
            except _native.HeapFullError:  # (a fragmented heap; or XRT's, which the process cannot see)
                if nbytes <= self.MIN_BYTES:
                    raise
                nbytes = max(self.MIN_BYTES, nbytes - (2 << 20))
        self.nbytes = nbytes
        return nbytes

    def release(self) -> bool:
        """Free the pair unless a run holds it (``overlay.heap_spare``); returns whether it did."""
        if not self.bos or not self.lock.acquire(blocking=False):
            return False
        try:
            self.bos, self.held, self.nbytes = [], [None, None], 0
        finally:
            self.lock.release()
        return True

    def holds(self, slot: int, lib: "Library", key: tuple) -> tuple | None:
        """What BO ``slot`` holds for ``lib``'s program of ``key``: (bytes, parity after it), or None."""
        held = self.held[slot]
        return held[2:] if held is not None and held[0]() is lib and held[1] == key else None

    def write(self, slot: int, piece: np.ndarray, held: tuple | None) -> Any:
        """Copy ``piece`` into BO ``slot`` (``held``: (Library, key, parity after it) of a program run again, or
        None); returns the BO."""
        bo = self.bos[slot]
        np.copyto(bo.map()[:piece.nbytes], piece.view(np.uint8))
        bo.sync_to_device(piece.nbytes, 0)
        self.held[slot] = None if held is None else (weakref.ref(held[0]), held[1], piece.nbytes, held[2])
        return bo


_PIECES = Pieces()
heap_spare(_PIECES.release)


class Guest(Protocol):
    """Other work of the process on the NPU that a program lets in between two of its pieces (``Library.run``):
    dispatches of another hardware context, run by other threads."""

    def waiting(self) -> bool:
        """Whether it waits for the NPU."""
        ...

    def lend(self) -> None:
        """Run what waits (the program's pieces so far have ended); returns once the NPU is the program's again."""
        ...


class Library(FusedElf):
    LIBRARY = True
    # bytes of assembled pieces kept for programs run again: every piece of a prefill's chunk sizes at both parities
    # (Qwen3.6-35B-A3B's 2048-token chunk: 83 pieces, 44 MB; a large piece assembled again ~1.3 ms of host time, on the
    # critical path where the previous piece is short)
    PIECES_KEPT = 512 << 20
    SPIN_US = SPIN_MARGIN_US  # (a piece's wait polls from this long before its shortest seen end: ``wait``)

    def __init__(self, name: str, operators: Iterable[ArtcOperator], *, pieces_kept: int = PIECES_KEPT):
        """``operators``: the library's entries (each operator object once: repeats are dropped), in order;
        ``pieces_kept``: bytes of assembled pieces kept."""
        ops = distinct(operators)
        super().__init__(name=name, runlist=[(op, *[f"e{e}_{k}" for k in range(len(op.arg_specs))])
                                             for e, op in enumerate(ops)])
        self._entry = {id(op): e for e, op in enumerate(ops)}
        self._asm: Assembler | None = None
        self._words: np.ndarray | None = None  # (the scratchpad's words: ``_values``)
        self._cache = PieceCache(pieces_kept)

    def _piece(self, items: Sequence[Item], a: int, b: int, parity: int) -> _Piece:
        """The piece of ``items[a:b]`` assembled from PDI parity ``parity`` (kept for a program run again); the
        assembler's parity is not changed."""
        hit = self._cache.get(items, a, b, parity)
        if hit is None:
            asm: Assembler = self._asm  # ty: ignore[invalid-assignment]  # (loaded: _load makes it)
            saved, asm.parity = asm.parity, parity
            try:
                hit = _Piece(items, asm.assemble(items[a:b]), asm.parity, asm.item_ops, asm.params)
            finally:
                asm.parity = saved
            self._cache.put(a, b, parity, hit)
        return hit

    def _configured(self, entry: int) -> int:
        """(the design's first entry: the one with a device, and so ELFs, of its own)"""
        return self._asm.blocks[entry].design

    def __contains__(self, op: ArtcOperator) -> bool:
        return id(op) in self._entry

    def items(self, runlist: Runlist, buffers: Mapping[str, Any], *,
              repeats: Mapping[ArtcOperator, int] | None = None) -> list[Item]:
        """A program's items: per run of ``runlist`` ((operator, *buffer names)) its entry and the device addresses of
        its arguments in ``buffers`` (host buffers by name; ``"NAME[a:b]"`` its bytes a .. b), each at least its
        argument's bytes (``get_arg_spec``: the NPU reads and writes that many from the address, past a smaller buffer
        into whatever the process maps after it), except a ``bound`` argument's (the positions its parameters reach,
        whatever the reference's end). An argument of ``heads`` > 1 has an address per head: ``"NAME[a:b:s]"`` places
        them s bytes apart (default: the argument's ``pitch``). ``repeats``: per operator, the copies of its runtime
        sequence's repeat regions (``repeat``; default none)."""
        ctx = self.load()._ctx  # (on XRT: open, its addresses)

        def addresses(op: ArtcOperator, i: int, name: str) -> list[int]:
            spec = op.arg_specs[i]
            base, start, end = parse_name(name)
            size = getattr(buffers[base], "_raw", buffers[base]).size
            end = size if end is None else end
            if not spec.bound and (end > size or end - start < spec.nbytes):
                raise ValueError(f"{self.name}: {type(op).__name__}'s argument {i} needs {spec.nbytes} bytes, {name} "
                                 f"has {min(end, size) - start}")
            step = name_step(name)
            if step is not None and spec.heads == 1:
                raise ValueError(f"{self.name}: {type(op).__name__}'s argument {i} has one head, {name} a step")
            a = txn.device_address(buffers[base], start, ctx)
            return [a + h * (spec.pitch if step is None else step) for h in range(spec.heads)]

        def entry(op: ArtcOperator) -> int:
            e, n = self._entry[id(op)], (repeats or {}).get(op, 0)
            if not n:
                return e
            strides = op.repeat_strides()
            return self._asm.variant(e, n, np.array([strides.get(i, 0) for i, spec in enumerate(op.arg_specs)
                                                     for _ in range(spec.heads)], np.int64))

        return [(entry(op), [a for i, n in enumerate(names) for a in addresses(op, i, n)]) for op, *names in runlist]

    def _load(self, elf: ParsedElf) -> None:
        super()._load(elf)
        code, bds = self._control_program(elf, lambda bd: 0)  # (the items' addresses: written per item)
        slots = []  # (entry e's item addresses in order; an argument of ``heads`` > 1: one per head, to the next head)
        for e, (op, *names) in enumerate(self.runlist):
            ends = []
            for spec, s in zip(op.arg_specs, map(self.layout.span, names), strict=True):
                ends += [(s.offset + h * spec.pitch, s.offset + (h + 1) * spec.pitch if h < spec.heads - 1 else
                          s.offset + s.nbytes) for h in range(spec.heads)]
            slots += [(a, b, e, j) for j, (a, b) in enumerate(ends)]
        census = neighbour_locks.load(self.build) if ctrlpkt.PACKETS else None
        self._asm = Assembler(code, bds, slots, census)
        assert len(self._asm.blocks) == len(self.runlist), (len(self._asm.blocks), len(self.runlist))
        self._dispatch_bufs = list(self._pdis.values())
        if self._asm.packet_bytes:  # (the configurations' control packets: ``ctrlpkt``)
            # (alone in an XRT buffer of its size: ``OverlayDevice.alloc_all``)
            (bo,) = self._device.alloc_host_buffers([-(-self._asm.packet_bytes // 4096) * 4096])
            self._asm.place(bo.map().view(np.uint32), txn.device_address(bo, 0, self._ctx))
            bo.sync_to_device()
            self._dispatch_bufs.append(bo)

    def prepare(self) -> None:
        """The hardware context and the process's piece BOs now (else at the first run): before a timed run, as the
        first context of a process wakes the NPU (~40 ms) and the BOs take ~8 ms."""
        self._kernel()
        with _PIECES.lock:
            _PIECES.ensure(self._device)

    def assemble(self, items: Sequence[Item], *, splits: Iterable[int] = ()) -> int:
        """The pieces of the program of ``items`` (``run``'s: cut at ``splits`` and at its hooks) from either PDI
        parity, kept for its runs: before a timed run (a program's first run at each parity assembles its pieces as it
        runs, ~1 ms each, and the NPU waits for most of them). Returns the bytes of the pieces it assembled (those
        not kept already), against ``room``."""
        with _PIECES.lock:
            asm = self.load()._asm
            bounds = asm.bounds(items, set(splits), _PIECES.ensure(self._device))
            nbytes = 0
            for parity in (0, 1):
                for a, b in itertools.pairwise(bounds):
                    kept = self._cache.get(items, a, b, parity)
                    piece = kept or self._piece(items, a, b, parity)
                    nbytes += 0 if kept else piece.code.nbytes
                    parity = piece.parity
            return nbytes

    def room(self) -> int:
        """Bytes of assembled pieces the library keeps before it drops them all (``assemble``)."""
        return self._cache.room

    def run(self, items: Sequence[Item], *, splits: Iterable[int] = (), bufs: Sequence[Any],
            hooks: Mapping[int, Callable[[], None]] | None = None, synced: Collection[int] = (),
            guest: Guest | None = None) -> int:
        """Dispatch the program of ``items`` (``items()``; consecutive items of one design share its configuration): a
        new piece of control code (a dispatch) at each item index of ``splits``, and where a piece would exceed the
        process's piece BOs (``Pieces``). ``bufs``: the data BOs the items address. ``hooks``: per item index of
        ``splits``, a host function called before the piece it starts is dispatched (while the previous one runs, the
        one before it ended: e.g. inputs that only later items read, outputs of two pieces back; an index of
        ``synced``: after the previous piece ended, its outputs read). Returns the dispatches.

        Each piece is dispatched as soon as it is assembled and its hook ran, then the next one is assembled (a piece
        not assembled before, ~1 ms of host time a MB, hides behind two pieces; behind a short one alone, such as an MoE
        layer's router before its host step, the NPU would wait for it; and with it the one after it where that one's
        hook runs beside a short piece), then the previous one is waited for: the
        firmware starts the piece at the previous one's end (a boundary waited for first: ~35 us more of idle NPU, the
        wait's wake-up and the submit), unless another process uses the NPU (``_native.turn_peers``): then the previous
        one ends first, and if that process waits for the NPU's turn (``overlay.npu_turn``) its dispatches run before
        this one (each piece configures the array again), so that it waits for one piece at most, not also for one
        queued behind it. ``guest``: other work of this process that waits for the NPU (several sequences' decode steps
        beside a prompt's chunk): where it waits at a piece's start, the previous piece ends first as well, and it runs
        (``Guest.lend``) before the piece. The calling thread runs on the CPU that takes the NPU's interrupts meanwhile
        (``irq_cpu``): it waits there (napping, then polling from shortly before the piece's shortest seen end), and the
        host work between pieces runs on that warm core (a thread let go after each wait ran it ~2.5x slower, on a CPU
        the scheduler woke for it)."""
        cpu = irq_cpu()
        with portable.on_cpu(cpu), _PIECES.lock:
            try:
                return self._run(items, splits=splits, bufs=bufs, hooks=hooks, synced=synced, cpu=cpu, guest=guest)
            except BaseException:  # (a hook's exception: the pieces dispatched end first, and with them the NPU's turn)
                with contextlib.suppress(_native.DispatchError):
                    self._kernel().dispatch_wait()
                raise

    def _run(self, items: Sequence[Item], *, splits: Iterable[int], bufs: Sequence[Any],
             hooks: Mapping[int, Callable[[], None]] | None, cpu: int, synced: Collection[int] = (),
             guest: Guest | None = None) -> int:
        asm: Assembler = self.load()._asm  # ty: ignore[invalid-assignment]  # (load makes it)
        kern = self._kernel()
        limit = _PIECES.ensure(self._device)
        bounds = asm.bounds(items, set(splits), limit)
        refs = self._dispatch_bufs + [b for b in bufs if all(b is not d for d in self._dispatch_bufs)]
        key = None
        submit = 0.0

        def wait(piece: _Flight, keep: int) -> float:
            """Wait for ``piece`` until ``keep`` pieces after it are pending: napping on the interrupts' CPU, then
            polling from shortly before its shortest seen end; returns its end. A DispatchError names the item that
            holds the operation the firmware reports."""
            start = piece.start
            est = self._cache.end(piece.items, piece.first, piece.end)
            after = int((start + est - submit) * 1e6) - self.SPIN_US if est is not None else 1 << 30  # (from submit)
            try:
                kern.dispatch_wait(max(0, after) if cpu >= 0 else -1, max(cpu, 0), keep)
            except _native.DispatchError as e:
                entry = self._note(e, piece)
                coredump.annotate(e, lambda: self.designs(entry))
                raise
            end = time.perf_counter()
            self._cache.note_end(piece.items, piece.first, piece.end, end - start)
            return end

        if len(bounds) == 2 and not hooks:  # (a program of one piece run again: still in the BO of its parity)
            key = (hash(tuple((e, tuple(addrs)) for e, addrs in items)), asm.parity, self._values().tobytes())
            held = _PIECES.holds(asm.parity, self, key)
            if held is not None:
                with npu_turn():
                    submit = time.perf_counter()
                    kern.dispatch_elf_async(_PIECES.bos[asm.parity], refs, held[0])
                cached = self._cache.get(items, 0, len(items), asm.parity)
                asm.parity = held[1]
                wait(_Flight(submit, items, 0, len(items), cached.item_ops if cached is not None else None), 0)
                return 1
        k, starts, nbytes = 0, [], 0
        last, end = None, 0.0  # (the piece dispatched last; the end of the one before it)
        for k, (a, b) in enumerate(itertools.pairwise(bounds)):
            starts.append(asm.parity)
            slot = asm.parity if key is not None else k % 2
            pc = self._filled(self._piece(items, a, b, asm.parity))
            piece, asm.parity, item_ops = pc.code, pc.parity, pc.item_ops
            nbytes += piece.nbytes
            if piece.nbytes > limit:
                raise ValueError(f"{self.name}: items {a}..{b} take {piece.nbytes} bytes of control code, more than "
                                 f"a piece BO's {limit}")
            # (slot k % 2: piece k - 2's, which has ended)
            bo = _PIECES.write(slot, piece, (self, key, asm.parity) if key is not None else None)
            if hooks and a in hooks:
                if a in synced and last is not None:  # (the hook reads the previous piece's outputs)
                    end = wait(last, 0)
                    last = None
                values = self._values().copy()
                hooks[a]()
                self._refill(bo, pc, values)
            ours = last is not None and guest is not None and guest.waiting()
            if last is not None and (ours or _native.turn_peers()):  # (none queued ahead of another's turn)
                end = wait(last, 0)
                last = None
                if _native.turn_contended():  # (another process's dispatches between the pieces)
                    _native.turn_pass()
                if ours:  # (this process's)
                    guest.lend()
            with npu_turn():  # (the piece's submit time: once the turn is this process's)
                submit = time.perf_counter()
                kern.dispatch_elf_async(bo, refs, piece.nbytes)
            if k + 2 < len(bounds):  # (piece k + 1 assembled behind piece k, while piece k - 1 still runs)
                c, after = bounds[k + 2], self._piece(items, b, bounds[k + 2], asm.parity)
                if k + 3 < len(bounds) and hooks and c in hooks and c not in synced:
                    # (and piece k + 2 where its hook runs beside piece k + 1: a short piece there, such as an MoE layer's
                    # gathered norm before its experts, hides the hook, not megabytes of control code to assemble too)
                    self._piece(items, c, bounds[k + 3], after.parity)
            if last is not None:
                end = wait(last, 1)  # (piece k - 1; piece k runs on from its end)
            last = _Flight(max(submit, end), items, a, b, item_ops)
        if key is not None and asm.parity != slot:
            self._ahead(items, key, asm)
        elif asm.parity != starts[0] and 2 * nbytes <= self._cache.limit:
            # (the next run's pieces start at the other parities: assembled while this one ends, if the cache holds both
            # runs' (else each would drop the other's), and no longer than the last piece runs)
            for (a, b), p in zip(itertools.pairwise(bounds), starts):
                if kern.dispatch_poll():
                    break
                self._piece(items, a, b, p ^ 1)
        wait(last, 0)
        return k + 1

    def _note(self, e: _native.DispatchError, piece: _Flight) -> int | None:
        """Add to a DispatchError where in the program the firmware was: the item and entry (operator) that hold the
        operation its health reports; returns the entry (None: unknown). Never raises."""
        try:
            n = f"{self.name}: piece of items {piece.first}..{piece.first + len(piece.item_ops or ())}"
            if piece.item_ops is None:
                e.add_note(f"{n} (no operation map)")
                return None
            i = txn.reported_op(e.health, piece.item_ops[-1])
            if i is None:
                e.add_note(f"{n}: {txn.no_op_note(e.health, piece.item_ops[-1])}")
                return None
            k = bisect.bisect_right(piece.item_ops, i)
            block, addrs = piece.items[piece.first + k]
            entry = self._asm.blocks[block].entry  # (a variant's: ``Assembler.variant``)
            start = piece.item_ops[k - 1] if k else 0
            e.add_note(f"{n}: operation {i} is in item {piece.first + k} (entry {entry}: "
                       f"{type(self.runlist[entry][0]).__name__}, operations {start}..{piece.item_ops[k]}; its arguments "
                       f"at {[hex(a) for a in addrs]})")
            return entry
        except Exception as note_error:  # noqa: BLE001 (the dispatch's error is the one to see)
            e.add_note(f"(no program position: {note_error!r})")
            return None

    def _ahead(self, items: Sequence[Item], key: tuple, asm: Assembler) -> None:
        """While a program of one piece runs from the BO of one parity: the program again from the other (its
        configurations' PDI slots swapped), assembled into that BO, so that a run again needs neither (a prompt's
        second chunk of a size: 6 ms)."""
        p = asm.parity
        key = (key[0], p, key[2])  # (the key of a run that starts at this parity)
        if _PIECES.holds(p, self, key) is not None:
            return
        piece = self._filled(self._piece(items, 0, len(items), p))
        _PIECES.write(p, piece.code, (self, key, piece.parity))

    def _values(self) -> np.ndarray:
        """The scratchpad's words (``set_params``; none without parameters)."""
        if self._scratchpad is None:
            return np.zeros(0, np.uint32)
        if self._words is None:
            self._words = self._scratchpad.map().view(np.uint32)
        return self._words

    def _refill(self, bo: Any, piece: _Piece, before: np.ndarray) -> None:
        """The words of ``piece``'s core parameters (in ``bo``) whose values changed from ``before`` (a hook's
        ``set_params``: an MoE layer's counts) written again, their lines flushed."""
        now = self._values()
        if not len(piece.params) or np.array_equal(now, before):
            return
        sel = piece.params[(now != before)[piece.params[:, 1]]]
        if len(sel):
            bo.map()[:piece.code.nbytes].view(np.uint32)[sel[:, 0]] = now[sel[:, 1]]
            bo.sync_lines(np.unique(4 * sel[:, 0] & ~63))

    def _filled(self, piece: _Piece) -> _Piece:
        """``piece`` with the values of its cores' parameter words (``Assembler.params``): the scratchpad's words of
        their slots, as the firmware's update would add them (``bdelide.host_params``)."""
        if len(piece.params):
            piece.code[piece.params[:, 0]] = self._values()[piece.params[:, 1]]
        return piece

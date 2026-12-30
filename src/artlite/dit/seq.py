"""Host-built transactions of the DiT overlay (``design``): memtile and shim tasks handed over by the memtile's locks.

Unlike the vision overlay's ops (``vision.seq``: a gate per op, tensors resident in the memtiles), the DiT's tensors
live in DDR and stream through the memtiles: every handover is a lock the tasks' BDs take and give
(``design.MEM_LOCKS``; the GEMM's protocol: ``gemm.Gemm.issue``). So the command processor waits only for queue depth
(4 tasks a channel: the oldest task's token) and BD reuse (a BD is rewritten once its last task is complete), never for
an op: an op that reads what an earlier op of the dispatch drained waits for those drains (``fence``). A new op keeps
the rules of the ``npu-overlay`` skill (push order, fences, BD reuse) at every size the model takes.

``finish`` checks the dispatch before it can reach the NPU (a hung DMA can leave the NPU dead until a reboot): every
flow's bytes in equal its bytes out (the cores' side from ``core``: the A objects, B slots and output chunks their
commands take and give; every row's output chunks the drain's rounds), every memtile lock ends where it started (each
BD run's acquires and releases), and every walk stays inside its memory with no dimension of size 1.

Memtile BDs: the outputs' pinned ones (``design.PINNED``: per core row its receiving BD, the drain's chain over the rows),
written by ``mode``, and per channel number a pool (``design.POOLS``): a BD that holds a chain's BD (its words, its link
included) is reused, else the pool's least recently used one is rewritten. Shim BDs: per channel a range (``SHIM_BDS``),
a task's chain taking the next ones in turn (each BD's last task complete first).

The outputs land in one of two kinds of memory a column (``mode``): rings (``design.out_ring``: per core row nr chunks,
a receive taking an empty slot, the drain giving it back), or a residual GEMM's areas (``Area``: per core row a pass's
residual objects, then its output chunks in the same bytes, so that the drain may lag a whole pass behind: the pass's
residual fill takes the area once the previous pass's outputs are all drained; an output chunk lands in bytes whose
residual the core has already taken, so the receive takes no lock). The drain takes a chunk of every row in turn, or
(halves: a 64-channel pass's pieces) a half. A change of either waits for the column's drain to finish, then rewrites
the pinned BDs (positions 0) and sets their locks.
"""

import collections
from dataclasses import dataclass

import numpy as np

from .. import txn
from ..operators.design import COLS, ROWS
from ..txn import HardwareLimitError
from . import core as K
from . import design as D

BD_NAMES = txn.MEM_BDS + txn.SHIM_BDS  # (a column's BDs in ``DitSeq.state``: the memtile's, then the shim's)
SHIM_BDS = {(txn.MM2S, 0): (0, 1, 2, 3), (txn.MM2S, 1): (4, 5, 6, 7), (txn.S2MM, 0): tuple(range(8, 16))}

type Key = tuple[int, int, int, int]  # (a channel: row 0 shim / 1 memtile, col, dir, ch)
type Ref = tuple[Key, int]  # (a push: its channel and number)
type FlowKey = tuple[str, int, int, int | str]  # (side, col, dir, ch); core sides: ("core", col, row, "a" | "b" | "o")


@dataclass
class Task:
    """A memtile task: its chain of BDs (``txn.mem_bd_words`` keywords; locks (lock, value) per BD), its runs."""

    chain: list[dict]
    repeat: int = 1


@dataclass
class ShimTask:
    """A shim task: its chain of BDs (``txn.Txn.shim_bd`` keywords: address, nbytes, dims, iteration), its runs."""

    chain: list[dict]
    repeat: int = 1


@dataclass(frozen=True)
class Area:
    """A residual GEMM's output areas in a memtile (``gemm.Gemm.area``): per core row ``na`` chunks, row r's from base
    + r na ``OCH``; a pass's ``opp`` output chunks from its start."""

    base: int
    na: int
    opp: int


def check_mem_bd(bd: dict) -> None:
    """A memtile BD's walk: inside the memtile, no dimension of size 1 (one hangs the DMA)."""
    n = bd["nwords"]
    if any(size == 1 for size, _ in bd.get("dims") or []):
        raise HardwareLimitError(f"memtile BD dims {bd['dims']}: a dimension of size 1")
    dims = bd.get("dims") or [(n, 1)]
    far, inner = 0, 1  # (the walk's farthest word: each dimension's last index, the outermost's from the length)
    for i, (size, stride) in enumerate(dims):
        k = (n - 1) // inner if i == len(dims) - 1 or not size else min(size - 1, (n - 1) // inner)
        far += k * stride
        inner *= size or 1
    step, count = bd.get("iteration") or (0, 1)
    if 4 * (bd["addr"] // 4 + far + 1 + (count - 1) * step) > D.MEMTILE:
        raise HardwareLimitError(f"memtile BD at {bd['addr']} (dims {dims}, iteration {(step, count)}) walks past the "
                                 f"memtile")


@dataclass
class _Queue:
    """A channel's pushes (their count) and how many of them are known complete (from the polls of its status)."""

    n: int = 0
    done: int = 0


# a DMA channel's status register (memtile: S2MM 0xA0660 + 4 ch, MM2S 0xA0680 + 4 ch; shim: txn.QUEUE_STATUS):
# Task_Queue_Size bits 22:20 (the tasks queued), Channel_Running bit 19 (a transfer or a queued task)
ROOM, EMPTY, IDLE = 1 << 22, 7 << 20, 1 << 19  # (the masks a poll waits to read as zero)
UNPROVEN = {ROOM: 4, EMPTY: 1, IDLE: 0}  # (per mask, the newest pushes a poll leaves unproven: all others complete)


def status_register(key: Key) -> int:
    """The tile address of the status register of channel ``key`` (row 0 / 1, col, dir, ch)."""
    row, col, d, ch = key
    if row == 1:
        return txn.tile_address(col, 1, (0xA0660 if d == txn.S2MM else 0xA0680) + 4 * ch)
    return txn.tile_address(col, 0, txn.QUEUE_STATUS[d][ch])


class DitSeq:
    """A dispatch's transaction under construction (``mem`` / ``shim`` / ``finish``)."""

    def __init__(self, *, nr: int = 2) -> None:
        """nr: the output rings' chunks (``gemm.Gemm.max_nr``: what the dispatch's GEMMs leave room for)."""
        assert 2 <= nr <= D.NR_MAX, nr
        self.nr = nr
        self.t = txn.Txn()
        for col in range(COLS):  # (each core's column, for its phase: ``core``)
            for row in range(ROWS):
                self.t.write32(txn.tile_address(col, row + 2, D.L1["ext"] + 4 * K.EXT_COL), col)
        self._q: dict[Key, _Queue] = collections.defaultdict(_Queue)  # (a channel -> its pushes)
        self._mem_held: list[list[list[int] | None]] = [[None] * txn.MEM_BDS for _ in range(COLS)]
        self._mem_user: list[list[Ref | None]] = [[None] * txn.MEM_BDS for _ in range(COLS)]
        self._lru = [[-1] * txn.MEM_BDS for _ in range(COLS)]
        self._tick = 0
        # (memtile BDs' Iteration_Current: the DMA advances it at each load of the BD, a write sets it. Per BD its
        # value; per channel and iteration (step, count) the loads since the segments last changed, where a task of
        # that iteration starts: so a fill and the sends of its segments stay in step whether their BDs are reused
        # or rewritten)
        self._mem_phase = [[0] * txn.MEM_BDS for _ in range(COLS)]
        self._iters: dict[tuple[Key, int, int], int] = collections.Counter()
        self._shim_user: dict[tuple[int, int], Ref] = {}  # (col, shim BD) -> its last push
        self._shim_turn: dict[Key, int] = collections.defaultdict(int)
        self.flows: dict[FlowKey, int] = collections.Counter()  # (bytes)
        self.locks: dict[tuple[int, int], int] = collections.Counter()  # (col, lock) -> net releases
        self.seg: tuple[int, int] | None = None  # (the A strips' segments: count, words; ``segments``)
        self._mode: list[tuple[bool, Area | None] | None] = [None] * COLS  # (per column: halves, its area or rings)
        self.floor = [D.MEMTILE] * COLS  # (per column: the lowest byte that outputs or residuals pushed so far use)
        for c in range(COLS):
            for lk, v in D.MEM_LOCKS.items():  # (the A strip's FREE locks: ``segments``)
                self.t.lock_set(c, 1, lk, v)
            self.mode(c)

    def mode(self, col: int, *, halves: bool = False, area: Area | None = None) -> None:
        """Column col's outputs from here on: into the rings, or the areas ``area``; drained a chunk or (halves) half a
        chunk of every row a round. A change waits for the column's drain to finish (every chunk received drained),
        checks that the outputs' locks are back where they started, rewrites the receiving BDs and the drain chain
        and sets the locks (rings: OE r the ring's half chunks; areas: RE r a pass's)."""
        self.floor[col] = min(self.floor[col], area.base if area else D.out_ring(self.nr))
        if (halves, area) == self._mode[col]:
            return
        self._quiet(col)
        locks = [lk + r for lk in (D.L_OE, D.L_OF, D.L_RE, D.L_RF) for r in range(4)]
        if bad := [f"{lk}: {self.locks[col, lk]:+d}" for lk in locks if self.locks[col, lk]]:
            raise HardwareLimitError(f"column {col}: its outputs' locks not at their start ({', '.join(bad)})")
        self._mode[col] = (halves, area)
        h = 2 if halves else 1
        for r in range(4):
            if area:
                addr, n, back, take = area.base + r * area.na * D.OCH, area.opp, D.L_RE + r, None
            else:
                addr, n, back = D.out_ring(self.nr) + r * self.nr * D.OCH, self.nr, D.L_OE + r
                take = (txn.mem_lock(D.L_OE + r), 2, True)
            self.t.mem_bd(col, D.PINNED[r][0], txn.mem_bd_words(
                addr=addr, nwords=D.OCH // 4, iteration=(D.OCH // 4, n), acquire=take,
                release=(txn.mem_lock(D.L_OF + r), 2)))
            self.t.mem_bd(col, D.PINNED[4][r], txn.mem_bd_words(
                addr=addr, nwords=D.OCH // 4 // h, iteration=(D.OCH // 4 // h, n * h),
                acquire=(txn.mem_lock(D.L_OF + r), 2 // h, True), release=(txn.mem_lock(back), 2 // h),
                next_bd=D.PINNED[4][r + 1] if r + 1 < 4 else None))
            for lk, v in ((D.L_OE, 0 if area else 2 * self.nr), (D.L_OF, 0), (D.L_RE, 2 * area.opp if area else 0),
                          (D.L_RF, 0)):
                self.t.lock_set(col, 1, lk + r, v)

    def _quiet(self, col: int) -> None:
        """Until the column's drain is complete (and so every receive: each drained chunk was received)."""
        key = (1, col, txn.MM2S, 4)
        if self._q[key].n > self._q[key].done:
            self._poll(key, IDLE)
        for r in range(4):
            q = self._q[1, col, txn.S2MM, r]
            q.done = q.n

    def below(self, col: int, end: int) -> None:
        """Before a fill of the column's memtile bytes below ``end``: where they reach outputs or residuals still in
        flight (an earlier GEMM's areas over a later one's A strip), its drain finishes first."""
        if end > self.floor[col]:
            self._quiet(col)
            self.floor[col] = D.MEMTILE

    # -- completion: polls of the channels' status registers (a poll that never ends is a TDR the driver recovers
    # from, with the operation index of the poll; no task-complete tokens)
    def _poll(self, key: Key, mask: int) -> None:
        """Until the channel's status reads zero under ``mask`` (ROOM: fewer than 4 tasks queued, so all but the
        newest 4 pushed are complete; EMPTY: none queued, all but the newest complete; IDLE: all complete)."""
        q = self._q[key]
        self.t.maskpoll32(status_register(key), 0, mask)
        q.done = max(q.done, q.n - UNPROVEN[mask])

    def _wait(self, key: Key, push: int) -> None:
        """Until push number ``push`` of the channel ``key`` is complete (a channel completes in order): the weakest
        poll that proves it."""
        q = self._q[key]
        if push < q.done:
            return
        self._poll(key, ROOM if push <= q.n - 5 else EMPTY if push <= q.n - 2 else IDLE)

    def _slot(self, key: Key) -> None:
        """Room in the channel's queue before a push (a push onto a full queue is dropped: the builder polls the same
        bit before a shim push it cannot prove a free slot for, ``array.sequence``): polled where 4 tasks may be
        outstanding."""
        q = self._q[key]
        if q.n - q.done >= txn.QUEUE_DEPTH:
            self._poll(key, ROOM)

    def _pushed(self, key: Key) -> Ref:
        """A push onto the channel ``key`` counted: its (queue key, push number)."""
        q = self._q[key]
        q.n += 1
        return key, q.n - 1

    # -- memtile
    def _mem_bds(self, col: int, ch: int, task: Task, phases: list[int]) -> list[int]:
        """The BD ids of a task's chain on memtile channel number ``ch``, from its tail: a pool BD that holds a BD's
        words (its link included) at the iteration step the BD starts at (``phases``) is reused, else the least recently
        used one is rewritten (its last task complete) with that step."""
        held, users, lru, phase = self._mem_held[col], self._mem_user[col], self._lru[col], self._mem_phase[col]
        pool = D.POOLS[ch]
        if len(task.chain) > len(pool):
            raise HardwareLimitError(f"memtile channel {ch}: a chain of {len(task.chain)} BDs, a pool of {len(pool)}")
        ids: list[int] = []
        nxt = None
        for bd, ph in zip(reversed(task.chain), reversed(phases), strict=True):
            w = self._words(bd, nxt)
            b = next((b for b in pool if held[b] == w and phase[b] == ph and b not in ids), None)
            if b is None:
                b = min((b for b in pool if b not in ids), key=lru.__getitem__)
                if (user := users[b]) is not None:
                    self._wait(*user)
                self.t.mem_bd(col, b, [*w[:6], w[6] | ph << txn.MEM_ITER_CURRENT, *w[7:]] if ph else w)
                held[b], phase[b] = w, ph
            ids.insert(0, b)
            nxt = b
        for b in ids:
            self._tick += 1
            lru[b] = self._tick
        return ids

    @staticmethod
    def _words(bd: dict, nxt: int | None) -> list[int]:
        kw = dict(bd)
        if kw.get("acquire") is not None:
            lk, v = kw["acquire"]
            kw["acquire"] = (txn.mem_lock(lk), v, True)
        if kw.get("release") is not None:
            lk, v = kw["release"]
            kw["release"] = (txn.mem_lock(lk), v)
        return txn.mem_bd_words(**kw, next_bd=nxt)

    def mem(self, col: int, d: int, ch: int, task: Task) -> None:
        """Push a memtile task: its BDs with an iteration start where the channel's tasks of that iteration left it
        since the segments last changed (step 0 after a change)."""
        if not 1 <= task.repeat <= 256:
            raise HardwareLimitError(f"memtile task repeat {task.repeat}: 1 .. 256")
        key = (1, col, d, ch)
        for bd in task.chain:
            check_mem_bd(bd)
            self.flows[("mem", col, d, ch)] += 4 * bd["nwords"] * task.repeat
            if bd.get("acquire") is not None:
                self.locks[col, bd["acquire"][0]] -= bd["acquire"][1] * task.repeat
            if bd.get("release") is not None:
                self.locks[col, bd["release"][0]] += bd["release"][1] * task.repeat
        self._slot(key)
        its = [(key, *bd["iteration"]) if bd.get("iteration") and bd["iteration"][1] > 1 else None for bd in task.chain]
        phases = [self._iters[it] % it[2] if it else 0 for it in its]
        ids = self._mem_bds(col, ch, task, phases)
        self.t.mem_push(col, d, ch, ids[0], repeat=task.repeat)
        ref = self._pushed(key)
        for b in ids:
            self._mem_user[col][b] = ref
        for b, it, ph in zip(ids, its, phases, strict=True):
            if it:
                self._mem_phase[col][b] = (ph + task.repeat) % it[2]
        for it in set(its) - {None}:
            self._iters[it] += task.repeat

    # -- shim
    def shim(self, col: int, d: int, ch: int, task: ShimTask) -> None:
        """Push a shim task (its chain on the channel's next BDs)."""
        key = (0, col, d, ch)
        for bd in task.chain:
            if bd.get("dims") is not None and 1 in bd["dims"][:2]:
                raise HardwareLimitError(f"shim BD dims {bd['dims']}: a dimension of size 1")
            self.flows[("shim", col, d, ch)] += bd["nbytes"] * task.repeat
        self._slot(key)
        bds = SHIM_BDS[(d, ch)]
        n = len(task.chain)
        if n > len(bds):
            raise HardwareLimitError(f"shim channel {(d, ch)}: a chain of {n} BDs, {len(bds)} of them")
        turn = self._shim_turn[key]
        ids = [bds[(turn + i) % len(bds)] for i in range(n)]
        self._shim_turn[key] = turn + n
        for b in ids:
            if (u := self._shim_user.get((col, b))) is not None:
                self._wait(*u)
        for i, (b, bd) in enumerate(zip(ids, task.chain, strict=True)):
            self.t.shim_bd(col, b, next_bd=ids[i + 1] if i + 1 < n else None, **bd)
        self.t.shim_push(col, d, ch, ids[0], repeat=task.repeat)
        ref = self._pushed(key)
        for b in ids:
            self._shim_user[(col, b)] = ref

    def core(self, col: int, row: int, *, a: int = 0, b: int = 0, o: int = 0) -> None:
        """What core (col, row)'s commands take and give: a A objects, b B slots, o output chunks (``check``)."""
        self.flows[("core", col, row, "a")] += a * D.A_OBJ
        self.flows[("core", col, row, "b")] += b * D.Q
        self.flows[("core", col, row, "o")] += o * D.OCH

    def receive(self, col: int, row: int, chunks: int) -> None:
        """Core row ``row``'s next ``chunks`` output chunks into its ring or area (the pinned receive BD; tasks of <=
        256)."""
        self.flows[("mem", col, txn.S2MM, row)] += chunks * D.OCH
        mode = self._mode[col]
        assert mode is not None  # (``__init__`` set every column's)
        if mode[1] is None:
            self.locks[col, D.L_OE + row] -= 2 * chunks
        self.locks[col, D.L_OF + row] += 2 * chunks
        for k in range(0, chunks, 256):
            key = (1, col, txn.S2MM, row)
            self._slot(key)
            self.t.mem_push(col, txn.S2MM, row, D.PINNED[row][0], repeat=min(256, chunks - k))
            self._pushed(key)

    def drain(self, col: int, chunks: int) -> None:
        """The column's next ``chunks`` chunks of every core row to shim S2MM 0, in rounds (``mode``)."""
        self.flows[("mem", col, txn.MM2S, 4)] += 4 * chunks * D.OCH
        mode = self._mode[col]
        assert mode is not None  # (``__init__`` set every column's)
        halves, area = mode
        for r in range(4):
            self.locks[col, D.L_OF + r] -= 2 * chunks
            self.locks[col, (D.L_RE if area else D.L_OE) + r] += 2 * chunks
        key = (1, col, txn.MM2S, 4)
        rounds = chunks * (2 if halves else 1)
        for k in range(0, rounds, 256):
            self._slot(key)
            self.t.mem_push(col, txn.MM2S, 4, D.PINNED[4][0], repeat=min(256, rounds - k))
            self._pushed(key)

    def segments(self, g: int, words: int) -> None:
        """The next strips' segments: g of ``words`` words from address 0. Where they change, every send so far is
        complete first (each row's last passes gave back every segment: no fill overwrites a segment still read),
        then the FREE locks are set to g."""
        if (g, words) == self.seg:
            return
        for c in range(COLS):
            for r in range(4):
                key = (1, c, txn.MM2S, r)
                if self.seg is not None and self._q[key].n > self._q[key].done:
                    self._poll(key, IDLE)
                self.t.lock_set(c, 1, D.L_FREE + r, g)
        self.seg = (g, words)
        self._iters.clear()  # (every send complete: the next tasks start their iterations at step 0)

    def gate(self, col: int, g: int) -> None:
        """The column's gate for a strip of g segments (MM2S 5, a word a BD, looped back): per segment the four rows'
        FREEs -> FILL_OK (the fill), FILL_DONE -> the four rows' FULLs."""
        w = {"addr": D.GATE, "nwords": 1}
        chain = [w | {"acquire": (D.L_FREE + r, 1)} for r in range(4)]
        chain[-1]["release"] = (D.L_FILL_OK, 1)
        chain += [w | {"release": (D.L_FULL + r, 1)} for r in range(4)]
        chain[4]["acquire"] = (D.L_FILL_DONE, 1)
        self.mem(col, txn.MM2S, 5, Task(chain, repeat=g))

    def fence(self) -> None:
        """Until every drain so far is complete (their outputs in DDR: the next fills may read them)."""
        for c in range(COLS):
            key = (0, c, txn.S2MM, 0)
            if self._q[key].n > self._q[key].done:
                self._poll(key, IDLE)

    # -- the state (``pieces``)
    def state(self) -> tuple[tuple, np.ndarray]:
        """What the words of the ops to come depend on (hashable; the pushes counted back from each channel's last, a
        complete one None), and the BDs by the names it gives them (``BD_NAMES`` a column): a pool's BDs share its
        numbers from the least recently used on, a shim channel's from the next one on. Two dispatches in equal states
        give an op the same words but for the numbers of the BDs with the same names."""
        bds = np.arange(COLS * BD_NAMES).reshape(COLS, BD_NAMES)
        for c in range(COLS):
            for pool in D.POOLS.values():
                bds[c, list(pool)] = c * BD_NAMES + np.array(sorted(pool, key=self._lru[c].__getitem__))
            for (d, ch), pool in SHIM_BDS.items():
                k = self._shim_turn[0, c, d, ch] % len(pool)
                bds[c, [txn.MEM_BDS + b for b in pool]] = c * BD_NAMES + txn.MEM_BDS + np.array(pool[k:] + pool[:k])
        name = np.empty(bds.size, np.int64)
        name[bds.ravel()] = np.arange(bds.size)
        name = name.reshape(bds.shape) % BD_NAMES

        def back(ref: Ref | None) -> Ref | None:
            if ref is None or ref[1] < self._q[ref[0]].done:
                return None
            return ref[0], self._q[ref[0]].n - ref[1]

        def held(c: int, b: int) -> tuple:
            w = self._mem_held[c][b]
            if w is not None and w[1] >> 19 & 1:  # (its next BD by name)
                w = [w[0], w[1] & ~(0x3F << 20) | int(name[c, w[1] >> 20 & 0x3F]) << 20, *w[2:]]
            return (None if w is None else tuple(w), back(self._mem_user[c][b]), self._mem_phase[c][b],
                    self._lru[c][b] >= 0)

        pools = [b for pool in D.POOLS.values() for b in pool]
        mem = tuple(tuple(held(c, b % BD_NAMES) for b in bds[c, pools].tolist()) for c in range(COLS))
        shim = tuple(tuple(back(self._shim_user.get((c, b % BD_NAMES - txn.MEM_BDS)))
                           for b in bds[c, txn.MEM_BDS:].tolist()) for c in range(COLS))
        queues = tuple((key, q.n - q.done) for key, q in self._q.items())
        iters = frozenset((it, v % it[2]) for it, v in self._iters.items() if v % it[2])
        locks = frozenset((k, v) for k, v in self.locks.items() if v)
        return (queues, mem, shim, iters, self.seg, tuple(self._mode), tuple(self.floor), locks, self.nr), bds.ravel()

    def load(self, state: tuple, bds: np.ndarray) -> None:
        """This dispatch in ``state`` on the BDs ``bds`` (``state()``'s) after operations put into it as words; its flows
        and locks counted by whoever put them."""
        queues, mem, shim, iters, self.seg, mode, floor, _, _ = state
        self._mode, self.floor = list(mode), list(floor)
        self._q.clear()
        for key, pending in queues:
            self._q[key] = _Queue(n=0, done=-pending)

        def ref(back: Ref | None) -> Ref | None:
            return None if back is None else (back[0], -back[1])

        bds = bds.reshape(COLS, BD_NAMES) % BD_NAMES
        pools = [b for pool in D.POOLS.values() for b in pool]
        for c in range(COLS):
            real = bds[c].tolist()
            for tick, (name, (w, user, phase, used)) in enumerate(zip(pools, mem[c], strict=True)):
                b = real[name]
                if w is not None:
                    w = list(w)
                    if w[1] >> 19 & 1:
                        w[1] = w[1] & ~(0x3F << 20) | real[w[1] >> 20 & 0x3F] << 20
                self._mem_held[c][b], self._mem_user[c][b], self._mem_phase[c][b] = w, ref(user), phase
                self._lru[c][b] = tick if used else -1  # (their order in a pool is all that counts)
            for (d, ch), pool in SHIM_BDS.items():
                self._shim_turn[0, c, d, ch] = pool.index(real[txn.MEM_BDS + pool[0]] - txn.MEM_BDS)
            for name, back in enumerate(shim[c]):
                b = real[txn.MEM_BDS + name] - txn.MEM_BDS
                if back is None:
                    self._shim_user.pop((c, b), None)
                else:
                    self._shim_user[c, b] = ref(back)  # ty: ignore[invalid-assignment]  # (None only for None)
        self._tick = txn.MEM_BDS
        self._iters.clear()
        self._iters.update(dict(iters))

    def check(self) -> None:
        """Every flow's bytes in = its bytes out, every memtile lock back to its start (HardwareLimitError)."""
        f, bad = self.flows, []
        for c in range(COLS):
            pairs: list[tuple[FlowKey, FlowKey]] = [(("shim", c, txn.MM2S, 0), ("mem", c, txn.S2MM, 4)),
                     (("mem", c, txn.MM2S, 4), ("shim", c, txn.S2MM, 0))]
            pairs += [(("mem", c, txn.MM2S, r), ("core", c, r, "a")) for r in range(4)]
            pairs += [(("core", c, r, "o"), ("mem", c, txn.S2MM, r)) for r in range(4)]
            pairs += [(("shim", D.B_SHIM[r], txn.MM2S, 1), ("core", c, r, "b")) for r in range(4)]
            bad += [f"{a}: {f[a]} B, {b}: {f[b]} B" for a, b in pairs if f[a] != f[b]]
            bad += [f"column {c} row {r}: {f['mem', c, txn.S2MM, r]} B received, the drain's rounds "
                    f"{f['mem', c, txn.MM2S, 4] // 4} B" for r in range(4)
                    if 4 * f["mem", c, txn.S2MM, r] != f["mem", c, txn.MM2S, 4]]  # (a round: a chunk of every row)
            bad += [f"column {c} lock {lk}: {v:+d} at the end" for (cc, lk), v in self.locks.items() if cc == c and v]
        if bad:
            raise HardwareLimitError("the dispatch does not balance: " + "; ".join(bad[:8]))

    def finish(self) -> np.ndarray:
        """The transaction (``check``ed): every task complete (the last push of every channel)."""
        self.check()
        for key, q in list(self._q.items()):
            if q.n > q.done:
                self._poll(key, IDLE)
        words = self.t.words()
        txn.verify_if_enabled(words, queues=False)
        return words


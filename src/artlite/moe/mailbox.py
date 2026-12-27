"""How a decode step on an expert pool (``moe.pool``) waits for the host inside its one dispatch.

An MoE layer's routing (``decode.route``) names experts, whose slots only the host knows, and some of them no slot holds
yet. So after each routing the array waits: the host reads the routing's objects in DDR, packs the missing experts into
slots, writes the slots' addresses into the routing's control packets and says go; then the packets run, and with them
the layer's experts. A layer whose experts are all resident costs a step ~2 us on Strix Halo. (A dispatch per layer in
place of the waits: ~85 us, and on Windows, where another program's context may have run between two dispatches, the code
pages again before each: 1.7x the step.)

The wait: each column's shim streams words from DDR into its own TileControl, as it does the control packets, on the X
channel, and those words push the channel's next task. Four BDs take part:

- ``M`` reads the layer's line, a push of ``T`` (wait) or of ``P`` (go): one word for the host to change;
- ``T`` reads the next entry of the inner list (its BD iterates over the ``INNER`` of them), a push of ``M``; the last
  entry pushes ``U``;
- ``U`` reads its entry of the outer list, which moves ``U``'s own address on to the next one and pushes ``M``;
- ``P`` (``P2`` its second task, two chains) is the control packets.

A turn (``M``, ``T``) takes ~0.7 us, and neither the cores nor the firmware take part in it.

The outer list ends: its last entry pushes ``P``. ``U``'s address moves on from one of a step's waits to the next, so
together they last ``INNER`` x ``OUTER`` turns at most and ``INNER`` more a layer (0.6 .. 0.9 s), and a dispatch always
ends by itself, well inside the driver's hang detection (2 s for a whole dispatch in some drivers), whatever became of
the host. (A kill during a dispatch that waits without an end often fails the next process's first dispatch.) A layer
that goes on without the host reads the image at its slot 0 (the routing's own addresses: ``M_RSTEP``), and the step
computes with wrong experts.

Such a step does not count (``run``): the host sums the time the array may have waited (``_native.PoolMailbox``), and
past ``BOUND_US``, less than the lists last, it lets the step end and runs it again. The experts packed meanwhile are
resident then, so on a slow disk a step still gets through, a few layers further with each run. For the sequence's
state the first run is a step whose tokens were all rejected; what it overwrote of the step's own inputs the caller
writes again (``run``'s ``again``).

The transaction's part: ``start`` once a step, then per MoE layer ``arm`` with the routing's transfers and ``hold`` after
the expert object's fill (``moe.steps``). The BDs are the X stream's second and third (complete by then: ``hold``) and
the C stream's second to fourth, ``U``'s kept from C for the whole step (``overlay.Sequence.reserve``)."""

from collections.abc import Callable

import numpy as np

from .. import _native, txn
from ..decode import route as MR
from ..decode.protocol import M_NITEM, items_at
from ..operators.design import COLS
from ..overlay import OverlayDevice, Sequence, Streamed, Transaction
from .ctl import ctl, push
from .pool import ExpertPool

P, P2, M, T, U = 5, 6, 9, 10, 11  # (the shim BDs; module docstring)
INNER, OUTER = 64, 16384  # (the lists' entries; a BD iterates over 64 at most)
BOUND_US = int(0.4 * INNER * OUTER)  # (a turn takes 0.58 us at least, in every power mode of Strix Halo)
TIMEOUT_US = 700_000  # (without a layer's routing: the dispatch failed or hangs, which its wait reports; that one reads
# the array's state after 1 s more, ``settings.HANG_DUMP``: before a hang detection at 2 s)
RUNS = 8  # (runs of a step at most, besides one per layer: each run gets further by one)
LINE, PUSH, ENTRY = 64, 12, 28  # (bytes: a layer's line, a push, an entry of the outer list: an address and a push)


def nbytes(layers: int) -> int:
    """The mailbox's bytes for a step of ``layers`` MoE layers: their lines, the inner and the outer list."""
    return LINE * layers + PUSH * INNER + ENTRY * OUTER


def _words(layers: int, address: int) -> np.ndarray:
    """The mailbox's words (uint32) at device address ``address``, every line saying wait."""
    lines = np.zeros((layers, LINE // 4), np.uint32)
    lines[:, :PUSH // 4] = push(txn.MM2S, 1, T)
    inner = np.array([push(txn.MM2S, 1, M)] * (INNER - 1) + [push(txn.MM2S, 1, U)], np.uint32)
    nxt = np.minimum(np.arange(1, OUTER + 1, dtype=np.int64), OUTER - 1)  # (the last one's next: itself)
    nxt = address + lines.nbytes + inner.nbytes + ENTRY * nxt
    entry = ctl(txn.SHIM_BD0 + txn.BD_BYTES * U + 4, [0, 0]) + push(txn.MM2S, 1, M)
    outer = np.tile(np.array(entry, np.uint32), (OUTER, 1))
    outer[:, 2], outer[:, 3] = nxt & 0xFFFFFFFF, nxt >> 32
    outer[-1, -1] = P
    return np.concatenate([a.ravel() for a in (lines, inner, outer)])


class Mailbox:
    """The waits of an overlay's steps on ``pool``: their words in ACT at byte ``at`` (``nbytes``), their part of a step's
    transaction, and the host's answers (``run``). ``cp``: per MoE layer the ACT offset of column 0's routing objects, a
    column's ``pitch`` bytes apart; ``slots``, ``chains``: the design's."""

    def __init__(self, pool: ExpertPool, dev: OverlayDevice, cp: dict[int, int], *, pitch: int, slots: int, chains: int,
                 at: int):
        base = dev.op.BD_BASE
        assert (base["X"], base["C"]) == (P - 1, M - 1), base
        self.pool, self.dev = pool, dev
        self.layers = list(cp)
        self.chains = chains
        self.lines = {L: dev.address("ACT", at + LINE * k) for k, L in enumerate(self.layers)}
        self.inner = dev.address("ACT", at + LINE * len(cp))
        self.outer = self.inner + PUSH * INNER
        words = _words(len(cp), dev.address("ACT", at))
        assert words.nbytes == nbytes(len(cp))
        act = dev.view("ACT")
        act[at:at + words.nbytes] = words.view(np.uint8)
        dev.flush("ACT", at, words.nbytes)
        meta = MR.rbuf_meta(self.chains)
        first = meta + items_at(self.chains)
        items = range(MR.max_items(self.chains))
        self.box = _native.PoolMailbox(
            act.view(np.uint32), cols=COLS, pitch=pitch // 4, count=meta + M_NITEM,
            items=[first + MR.item_words(slots) * i for i in items],
            addrs=[MR.address_word(i) for i in items],
            layers=[(cp[L] // 4, (at + LINE * k + PUSH) // 4 - 1, pool._group[L].id, pool._group[L].index[L],
                     pool.stride(L)) for k, L in enumerate(self.layers)],
            groups=[(g.slot, g.owner_layer, g.owner_expert, g.last, [pool.base + int(o) for o in g.offsets], pool.C)
                    for g in pool.groups],
            wait=T, go=P, bound_us=BOUND_US, timeout_us=TIMEOUT_US)
        for g in pool.groups:
            g.dirty = False

    # ------------------------------------------------------------------
    # A step's transaction
    # ------------------------------------------------------------------

    def start(self, seq: Sequence) -> None:
        """A step's start: ``U`` at the outer list's first entry."""
        seq.reserve("C")
        for c in range(COLS):
            seq.txn.shim_bd(c, U, address=self.outer, nbytes=ENTRY)

    def arm(self, seq: Sequence, L: int) -> None:
        """Layer L's ``M`` and ``T``: after the routing's transfers, C's drain on its first BD."""
        for c in range(COLS):
            seq.txn.shim_bd(c, T, address=self.inner, nbytes=PUSH, iteration=(PUSH // 4, INNER))
            seq.txn.shim_bd(c, M, address=self.lines[L], nbytes=PUSH)

    def hold(self, seq: Sequence, c: int, packets: int, tasks: int) -> None:
        """Column c's wait, then its control packets (at device address ``packets``: ``tasks`` control tasks,
        ``decode.route.step_chains``) and the array's A tasks: after the expert object's fill, which waits for the
        routing's drain."""
        busy, two = seq.complete("X", c, keep=1), tasks == 2
        assert not {P, P2 if two else P} & set(busy), busy
        seq.txn.shim_bd(c, P, address=packets, nbytes=4 * MR.PACKET_WORDS, next_bd=P2 if two else None)
        if two:
            seq.txn.shim_bd(c, P2, address=packets + 4 * MR.TASK2_AT, nbytes=4 * MR.PACKET_WORDS, acquire=(MR.LOCK_CH, 1))
        for _ in range(tasks):
            seq.device_task(c)
        seq.txn.shim_push(c, txn.MM2S, 1, M)

    # ------------------------------------------------------------------
    # The host
    # ------------------------------------------------------------------

    def run(self, transaction: Transaction | Streamed, again: Callable[[], None]) -> None:
        """Dispatch a step and answer its waits; returns after the last one, while the step runs on
        (``OverlayDevice.wait``). A run that does not count (module docstring) ends, ``again`` makes what it changed of
        what the step reads as it was before, and the step runs again."""
        for _ in range(len(self.layers) + RUNS):
            if self._run(transaction):
                return
            self.pool.void += 1
            again()
        raise RuntimeError(f"the experts of a step's {len(self.layers)} MoE layers were not in memory within "
                           f"{BOUND_US / 1e6:.2f} s in {len(self.layers) + RUNS} runs")

    def _sync(self) -> None:
        """Rebuild S3-FIFO queues for any stride group mutated outside decode (prefill or ``forget``)."""
        for g in self.pool.groups:
            if g.dirty:
                self.box.sync(g.id)
                g.dirty = False

    def _run(self, transaction: Transaction | Streamed) -> bool:
        pool, counts, L = self.pool, False, self.layers[0]
        pool.settle()
        self._sync()
        self.box.begin()
        self.dev.submit(transaction)
        try:
            for k, L in enumerate(self.layers):
                pool.release()  # (the pages of the last packs: while the array runs their layer)
                if not self._answer(k, L):
                    return False
            counts = True
        except BaseException:
            pool.forget(L)
            raise
        finally:
            if not counts:
                self.box.release()
                self.dev.wait()
                self.dev.stale = True  # (the system may have slept)
        return True

    def _answer(self, k: int, L: int) -> bool:
        """Layer L's experts, the k-th's, in slots and its go in time."""
        pool = self.pool
        g = pool._group[L]
        if g.dirty:
            self.box.sync(g.id)
            g.dirty = False
        pool.clock += 1
        got = self.box.serve(k, pool.clock, pool.missed)
        if got is None:
            return False
        n, m = got
        pool.served(L, n, m)
        return not m or self.box.go(k)


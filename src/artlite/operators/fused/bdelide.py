"""The RunOp of a library entry (``Run``): its control code with the cores' parameter words written by the host
(``host_params``), as it runs right after another of its design (``again``: task queue polls, only the parameter words
that change), without its shim channels' controller-id writes (``controller_ids``) and without the memory-tile BD
writes the registers already hold (``emit``)."""

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field, replace

import numpy as np

from ... import txn
from ...npu_regs import CORE_TILE, MEM_TILE

_QUEUE_STATUS = {q: s for d in txn.QUEUE for q, s in zip(txn.QUEUE[d], txn.QUEUE_STATUS[d])}
_SHIM_CTRL = frozenset(r for d in txn.CTRL for r in txn.CTRL[d])  # (the shim's DMA channel control registers)
_QUEUE_FULL = txn.QUEUE_DEPTH << 20  # (Task_Queue_Size, bits 22:20)


def _no_params() -> np.ndarray:
    return np.zeros((0, 2), np.int64)


@dataclass(eq=False)
class Run:
    """A RunOp's control code: its words, its operation count, the word of each data BD's address (bits 31:2; the next
    word's low half: bits 47:32), and per core parameter word the host writes (``host_params``) the word of its value
    and its scratchpad slot."""

    words: np.ndarray
    n_ops: int
    bd_words: np.ndarray
    params: np.ndarray = field(default_factory=_no_params)

    @functools.cached_property
    def ops(self) -> list[tuple[int, int]]:
        return txn.op_offsets(self.words)

    def _without(self, keep: np.ndarray, n_ops: int) -> Run:
        """This RunOp with only the words of ``keep`` (whole operations; ``n_ops`` left)."""
        shift = np.cumsum(~keep)  # (words dropped up to each word: a kept word moves back by as many)
        params = self.params[keep[self.params[:, 0]]]
        return Run(self.words[keep], n_ops, self.bd_words - shift[self.bd_words],
                   np.stack([params[:, 0] - shift[params[:, 0]], params[:, 1]], axis=1))

    @functools.cached_property
    def slots(self) -> frozenset[tuple[int, int]]:
        """The cores' parameter words (``params``): each one's address and its value's scratchpad slot."""
        return frozenset((int(self.words[v - 2]), int(s)) for v, s in self.params)

    @functools.cached_property
    def _again(self) -> dict[frozenset[tuple[int, int]], Run]:
        return {}

    def again(self, before: Run) -> Run:
        """This RunOp as it runs right after ``before``, a RunOp of the same design: a poll for a free slot in the
        channel's task queue before each shim task push (the previous run's unawaited tasks may still be queued, and a
        push onto a full queue is dropped; ``array.sequence`` inserts these polls where its queue proof state cannot
        rule that out), and without its writes of the cores' parameter words (``params``) that ``before`` left with the
        same slot's value: a dispatch has one value per slot. Entries of one design may read different parameters into
        one word (the parts of a chunk's attention: ``prefill.attn.GroupAttnOperator``). The parameter syncs' lock
        writes stay: a core that waits for its parameters per item takes one per run."""
        if (out := self._again.get(before.slots)) is None:
            out = self._again[before.slots] = self._after(before.slots)
        return out

    def _after(self, held: frozenset[tuple[int, int]]) -> Run:
        """``again`` where the cores' parameter words hold the values of ``held`` (``slots``)."""
        w, keep = self.words, np.ones(len(self.words), bool)
        drop = [v for v, s in self.params if (int(w[v - 2]), int(s)) in held]
        for v in drop:
            keep[v - 4:v + 2] = False  # (the write32: value at word 4 of 6)
        run = self._without(keep, self.n_ops - len(drop)) if drop else self
        w = run.words
        parts, at, last = [], [], 0
        for p, op in run.ops:
            reg = int(w[p + 2]) if op == txn.OP_WRITE else 0
            if op != txn.OP_WRITE or txn.address_row(reg) != 0 or (status := _QUEUE_STATUS.get(reg & 0xFFFFF)) is None:
                continue
            parts += [w[last:p],
                      np.array([txn.OP_MASKPOLL, 0, (reg & ~0xFFFFF) | status, 0, 0, _QUEUE_FULL, 28], np.uint32)]
            at.append(p)
            last = p
        parts.append(w[last:])

        def moved(words: np.ndarray) -> np.ndarray:  # (past the polls put before them)
            return words + 7 * np.searchsorted(np.asarray(at, np.int64), words, side="right")

        return Run(np.concatenate(parts), run.n_ops + len(at), moved(run.bd_words),
                   np.stack([moved(run.params[:, 0]), run.params[:, 1]], axis=1))

    @functools.cached_property
    def controller_ids(self) -> tuple[frozenset[tuple[int, int, int]], Run]:
        """Its maskwrites of a shim DMA channel's controller id ((register, value, mask): the builder's before the
        channel's token pushes, ``txn.CONTROLLER_ID`` in every design), and this RunOp without them, for a program that
        wrote them since the array reset (no configuration writes those registers, nor do control packets:
        ``Assembler``)."""
        w, keep, ids = self.words, np.ones(len(self.words), bool), set()
        for p, op in self.ops:
            if op == txn.OP_MASKWRITE and txn.address_row(reg := int(w[p + 2])) == 0 and reg & 0xFFFFF in _SHIM_CTRL \
                    and int(w[p + 5]) == 0x1F00:
                ids.add((reg, int(w[p + 4]), 0x1F00))
                keep[p:p + 7] = False
        return frozenset(ids), (self._without(keep, self.n_ops - int((~keep).sum()) // 7) if ids else self)

    @functools.cached_property
    def _bd_units(self) -> _BdUnits:
        return _bd_units(self.words, self.ops)

    def emit(self, state: np.ndarray) -> Run:
        """This RunOp without its memory-tile BD writes whose registers already hold their values. ``state``: per
        column and BD register word, the value since the last configuration (-1: unknown); updated."""
        units = self._bd_units
        if not len(units.start):
            return self
        held = (state[units.col, units.reg] == units.val) & (units.val >= 0)
        state[units.col[units.last], units.reg[units.last]] = units.val[units.last]
        if units.dup:
            return self
        drop = np.minimum.reduceat(held, units.first).astype(bool)
        if not drop.any():
            return self
        keep = np.ones(len(self.words), bool)
        for s, e in zip(units.start[drop], units.end[drop]):
            keep[s:e] = False
        return self._without(keep, self.n_ops - int(units.nops[drop].sum()))


def host_params(run: Run) -> Run:
    """``run`` with each sync of a core's parameter word (the builder's: a write32 of 0, then the firmware's add of
    the value from the scratchpad, ``txn.OP_UPDATE``, which reads the host's scratchpad: ~0.17 us, against 0.04 for a
    write32) as one write32 whose value the host writes at each dispatch (``params``: ``Library``): the slot's
    scratchpad word (the parameter's value << 2, ``ParameterScratchpad``), which the update leaves in the core's
    word."""
    ops, w = run.ops, run.words
    keep, params = np.ones(len(w), bool), []
    for (p, op), (q, nxt) in itertools.pairwise(ops):
        if op != txn.OP_WRITE or nxt != txn.OP_UPDATE:
            continue
        reg = int(w[p + 2])
        if txn.address_row(reg) >= 2 and (reg & 0xFFFFF) < CORE_TILE.data_bytes and w[p + 4] == 0 \
                and w[q + 2] == reg and (w[q] >> 16 & 0xFF) == txn.UPDATE_INCR:
            keep[q:q + 3] = False
            params.append((p + 4, int(w[q]) >> 8 & 0xFF))
    if not params:
        return run
    return replace(run, params=np.array(params, np.int64))._without(keep, run.n_ops - len(params))


@dataclass(eq=False)
class _BdUnits:
    """A run's memory-tile BD writes (each BD: its blockwrite and the masked writes of its fields right after it): per
    unit its word range and operation count; their registers (column, word index in the BD block) and the values the
    unit leaves (-1: a BD with an iteration, whose word 6 the DMA advances: never left out, unknown after); ``dup``: a
    register written by two units (the run is then kept whole)."""

    start: np.ndarray
    end: np.ndarray
    nops: np.ndarray
    first: np.ndarray  # (each unit's first entry in col / reg / val)
    col: np.ndarray
    reg: np.ndarray
    val: np.ndarray
    dup: bool
    last: np.ndarray  # (per register written, its last entry: the value the run leaves)


def _bd_units(run: np.ndarray, ops: list[tuple[int, int]]) -> _BdUnits:
    bds = MEM_TILE.bds
    ends = [p for p, _ in ops[1:]] + [len(run)]
    start, end, nops, first, col, reg, val = [], [], [], [], [], [], []
    k = 0
    while k < len(ops):
        p, op = ops[k]
        addr = int(run[p + 2]) if op == txn.OP_BLOCKWRITE else 0
        if (op != txn.OP_BLOCKWRITE or txn.address_row(addr) != 1
                or not bds[0] <= addr & 0xFFFFF < bds[1]):
            k += 1
            continue
        n = ends[k] - p - 4
        vals = {addr + 4 * i: int(v) for i, v in enumerate(run[p + 4:ends[k]])}
        j = k + 1  # (the writes into the BD right after its blockwrite)
        while (j < len(ops) and ops[j][1] in (txn.OP_WRITE, txn.OP_MASKWRITE)
               and addr <= int(run[ops[j][0] + 2]) < addr + 4 * n):
            q = ops[j][0]
            r, v = int(run[q + 2]), int(run[q + 4])
            m = int(run[q + 5]) if ops[j][1] == txn.OP_MASKWRITE else 0xFFFFFFFF
            vals[r] = (vals[r] & ~m & 0xFFFFFFFF) | (v & m)
            j += 1
        start.append(p)
        end.append(ends[j - 1])
        nops.append(j - k)
        first.append(len(col))
        iterated = vals.get(addr + 4 * MEM_TILE.iteration_word, 0) & MEM_TILE.iteration_mask
        for r, v in vals.items():
            col.append(r >> 25)
            reg.append(((r & 0xFFFFF) - bds[0]) // 4)
            val.append(-1 if iterated else v)
        k = j
    keys = list(zip(col, reg))
    last = sorted({key: i for i, key in enumerate(keys)}.values())
    a = functools.partial(np.array, dtype=np.int64)
    return _BdUnits(a(start), a(end), a(nops), a(first), a(col), a(reg), a(val), len(set(keys)) != len(keys), a(last))

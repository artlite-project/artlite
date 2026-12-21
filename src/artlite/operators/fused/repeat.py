"""Repeat regions: a part of an operator's runtime sequence that a library program puts any number of times per item
(``Library.items(repeats=)``), copy j with each of its BDs' addresses j strides further in its argument
(``ArtcOperator.repeat_strides``): work whose count depends on a runtime position (QSA's bands of full windows,
``prefill.attn256``) without a design per count.

The sequence brackets the part with ``begin()`` and ``end()``: writes of a shim tile's spare register (no hardware reads
it), which aiecc keeps in place in the entry's RunOp. The assembler leaves them out (``find``), and the part with them
unless an item repeats it (``expand``; a ``FusedOperator`` never does). The part finishes its own tasks before it ends:
its tasks carry no token, and it polls their channels until they are idle (``poll_idle``), so its copies rewrite the
same BDs, and the waits after it take the tokens they would take without it.

Periodic regions: a loop of the runtime sequence whose iterations differ only in values that grow by the same step each
period (``PERIOD`` iterations: a pass's or a token chunk's addresses, BD ids and tokens in turn), written as its head,
two periods between two markers (``periodic``), and its tail. aiecc lowers those iterations alone; the assembler writes
out the region's copies (``unroll``, in ``program``'s cut, before ``find``): copy j is copy 0 plus j times the
difference of copies 1 and 0, in every word and in its BDs' offsets. A copy keeps its tasks' tokens and waits, so the
loop's queue state must be periodic there: aiecc's queue model of the RunOp carries the pushes of the entries before it
(the queue-room polls it adds before a channel's first wait), which a head of the iterations in flight puts before the
region. The cut asserts that the two copies are one period apart. Only a ``Library`` cuts them; a ``FusedOperator``
and a standalone build refuse such a sequence.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from ... import txn
from .bdelide import Run

SPARE = 0x16000  # (a shim tile's NOC module Spare_Reg: written, never read)
BEGIN, END = 0xA51, 0xA52  # (the markers' values: its 16 bits)
MARK = txn.tile_address(0, 0, SPARE)
IDLE_MASK = 0x00780000  # (DMA_MM2S_Status: Task_Queue_Size, Channel_Running)
PERIOD = 2  # (iterations a period of ``periodic``: what the loops that use it keep in flight)
PERIODIC, PERIODIC_END = 0xA53, 0xA54  # (a periodic region's markers: the first with the copy count in bits 31:16)
PERIODIC_MARK = txn.tile_address(1, 0, SPARE)
_NAMED = (txn.OP_WRITE, txn.OP_MASKWRITE, txn.OP_MASKPOLL, txn.OP_BLOCKWRITE, txn.OP_UPDATE, txn.OP_TCT)


def begin() -> None:
    """Start a repeat region in the runtime sequence being built."""
    from aie.dialects.aiex import npu_write32

    npu_write32(SPARE, BEGIN, column=0, row=0)


def end() -> None:
    """End the repeat region started last."""
    from aie.dialects.aiex import npu_write32

    npu_write32(SPARE, END, column=0, row=0)


def poll_idle(columns: list[int]) -> None:
    """Wait (in the runtime sequence) until both shim MM2S channels of each column are idle: nothing queued, nothing
    running."""
    from aie.dialects._aiex_ops_gen import npu_maskpoll
    from aie.dialects.aiex import _as_i32

    for c in columns:
        for reg in txn.QUEUE_STATUS[txn.MM2S]:
            npu_maskpoll(_as_i32(reg), _as_i32(0), _as_i32(IDLE_MASK), column=c, row=0)


@dataclass(frozen=True, eq=False)
class Regions:
    """An entry's RunOp without its markers (each region once), its BDs' arguments and offsets in them (``Block``'s),
    and its regions: the word range of each in ``run.words``, and its operation count."""

    run: Run
    bd_arg: np.ndarray
    bd_rel: np.ndarray
    spans: tuple[tuple[int, int], ...]
    ops: tuple[int, ...]


def find(run: Run, bd_arg: np.ndarray, bd_rel: np.ndarray) -> Regions | None:
    """The repeat regions of a RunOp (None: no marker in it). A region holds no memory-tile BD (``Quiet`` and the BD
    elision see the RunOp as once)."""
    marks = [(p, int(run.words[p + 4]) & 0xFFFF) for p, op in run.ops
             if op == txn.OP_WRITE and int(run.words[p + 2]) == MARK]
    if not marks:
        return None
    assert [v for _, v in marks] == [BEGIN, END] * (len(marks) // 2), f"unpaired repeat markers {marks}"
    keep = np.ones(len(run.words), bool)
    for p, _ in marks:
        keep[p:p + 6] = False
    at = np.cumsum(keep) - keep  # (each kept word's index in the words without the markers)
    words = run.words[keep]
    starts = np.array([p for p, _ in run.ops], np.int64)
    memtile = np.array([op in (txn.OP_WRITE, txn.OP_BLOCKWRITE) and txn.address_row(int(run.words[p + 2])) == 1
                        for p, op in run.ops], bool)  # (each operation: a memory-tile write)
    spans, ops = [], []
    for (b, _), (e, _) in zip(marks[::2], marks[1::2], strict=True):
        lo, hi = np.searchsorted(starts, [b + 6, e])  # (the region's operations)
        spans.append((int(at[b + 6]), int(at[e])))
        ops.append(int(hi - lo))
        assert not memtile[lo:hi].any(), "a memory-tile write in a repeat region"
    params = np.stack([at[run.params[:, 0]], run.params[:, 1]], axis=1)
    return Regions(Run(words, run.n_ops - len(marks), at[run.bd_words], params), bd_arg, bd_rel, tuple(spans),
                   tuple(ops))


def expand(reg: Regions, n: int, strides: np.ndarray) -> tuple[Run, np.ndarray, np.ndarray]:
    """The RunOp with each region n times (copy j's BDs ``j * strides[arg]`` bytes further in their arguments), its
    BDs' arguments and offsets."""
    words, bd_words, params = reg.run.words, reg.run.bd_words, reg.run.params
    parts, out_w, out_p, out_arg, out_rel, last, size = [], [], [], [], [], 0, 0

    def take(a: int, b: int, shift: np.ndarray | int = 0) -> None:
        nonlocal size
        sel = (bd_words >= a) & (bd_words < b)
        parts.append(words[a:b])
        out_w.append(bd_words[sel] - a + size)
        out_p.append(params[(params[:, 0] >= a) & (params[:, 0] < b)] + [size - a, 0])
        out_arg.append(reg.bd_arg[sel])
        out_rel.append(reg.bd_rel[sel] + (shift[reg.bd_arg[sel]] if isinstance(shift, np.ndarray) else 0))
        size += b - a

    for a, b in reg.spans:
        take(last, a)
        for j in range(n):
            take(a, b, j * strides)
        last = b
    take(last, len(words))
    n_ops = reg.run.n_ops + sum((n - 1) * k for k in reg.ops)
    return (Run(np.concatenate(parts), n_ops, np.concatenate(out_w), np.concatenate(out_p)), np.concatenate(out_arg),
            np.concatenate(out_rel).astype(np.int64))


def periodic(n: int, *, head: int, tail: int) -> Iterable[int]:
    """The iterations of a runtime-sequence loop of n iterations whose middle is a periodic region: 0 .. head - 1, then
    two periods between the markers, then the last ``tail`` (one more where the middle is an odd count); the plain
    range where the middle has at most two periods."""
    tail += (n - head - tail) % PERIOD
    copies = (n - head - tail) // PERIOD
    if copies <= 2:
        return range(n)
    assert copies < 1 << 15, f"{copies} copies of a periodic region"
    return _periodic(n, head=head, tail=tail, copies=copies)


def _periodic(n: int, *, head: int, tail: int, copies: int) -> Iterator[int]:
    from aie.dialects.aiex import npu_write32

    yield from range(head)
    npu_write32(SPARE, PERIODIC | copies << 16, column=1, row=0)
    yield from range(head, head + 2 * PERIOD)
    npu_write32(SPARE, PERIODIC_END, column=1, row=0)
    yield from range(n - tail, n)


def unroll(run: Run, bd_arg: np.ndarray, bd_rel: np.ndarray) -> tuple[Run, np.ndarray, np.ndarray]:
    """The RunOp with each periodic region's copies written out, its BDs' arguments and offsets (the RunOp itself where
    it has none): the markers out, copy j = copy 0 + j (copy 1 - copy 0) in its words (mod 2^32) and in its BDs'
    offsets. Asserts that a region's two copies are one period apart: the same operations (opcode and register words)
    at the same words, the same BD words and arguments, the same parameter words and slots."""
    w, ops = run.words, run.ops
    marks = [(p, int(w[p + 4])) for p, op in ops if op == txn.OP_WRITE and int(w[p + 2]) == PERIODIC_MARK]
    if not marks:
        return run, bd_arg, bd_rel
    assert len(marks) % 2 == 0 and all(b & 0xFFFF == PERIODIC and e == PERIODIC_END
                                       for (_, b), (_, e) in zip(marks[::2], marks[1::2])), f"periodic markers {marks}"
    starts = np.array([p for p, _ in ops])
    codes = np.array([op for _, op in ops])
    bw, pw = run.bd_words, run.params[:, 0]
    words, bds, args, rels, pars = [], [], [], [], []
    size, last, n_ops = 0, 0, run.n_ops - len(marks)

    def put(a: int, b: int, part: np.ndarray, shift: np.ndarray | int = 0) -> None:
        """Words a .. b of the RunOp as ``part``, their BDs' offsets ``shift`` further."""
        nonlocal size
        sel, psel = (bw >= a) & (bw < b), (pw >= a) & (pw < b)
        words.append(part)
        bds.append(bw[sel] - a + size)
        args.append(bd_arg[sel])
        rels.append(bd_rel[sel] + shift)
        pars.append(run.params[psel] + [size - a, 0])
        size += b - a

    for (b, v), (e, _) in zip(marks[::2], marks[1::2]):
        put(last, b, w[last:b])
        a0, copies = b + 6, v >> 16
        h = (e - a0) // 2
        o0 = starts[(starts >= a0) & (starts < a0 + h)] - a0
        o1 = starts[(starts >= a0 + h) & (starts < e)] - a0 - h
        k0 = codes[(starts >= a0) & (starts < a0 + h)]
        same = (e - a0) % 2 == 0 and np.array_equal(o0, o1)
        if same:
            at = a0 + o0
            named = np.isin(k0, _NAMED)
            tct = at[k0 == txn.OP_TCT]
            same = (np.array_equal(w[at], w[at + h]) and np.array_equal(w[at[named] + 2], w[at[named] + h + 2])
                    and np.array_equal(w[tct + 3], w[tct + h + 3]))
        b0, b1 = (bw >= a0) & (bw < a0 + h), (bw >= a0 + h) & (bw < e)
        p0, p1 = (pw >= a0) & (pw < a0 + h), (pw >= a0 + h) & (pw < e)
        assert same and np.array_equal(bw[b0] + h, bw[b1]) and np.array_equal(bd_arg[b0], bd_arg[b1]) \
            and np.array_equal(pw[p0] + h, pw[p1]) and np.array_equal(run.params[p0, 1], run.params[p1, 1]), \
            f"the two copies of the periodic region at word {b} differ (halves of {(e - a0) / 2} words)"
        c0 = w[a0:a0 + h].astype(np.int64)
        d, dr = w[a0 + h:e].astype(np.int64) - c0, bd_rel[b1] - bd_rel[b0]
        for j in range(copies):
            put(a0, a0 + h, ((c0 + j * d) & 0xFFFFFFFF).astype(np.uint32), j * dr)
        n_ops += (copies - 2) * len(o0)
        last = e + 6
    put(last, len(w), w[last:])
    return (Run(np.concatenate(words), n_ops, np.concatenate(bds), np.concatenate(pars).reshape(-1, 2)),
            np.concatenate(args), np.concatenate(rels).astype(np.int64))

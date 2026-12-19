"""Repeat regions: a part of an operator's runtime sequence that a library program puts any number of times per item
(``Library.items(repeats=)``), copy j with each of its BDs' addresses j strides further in its argument
(``ArtcOperator.repeat_strides``): work whose count depends on a runtime position (QSA's bands of full windows,
``prefill.attn256``) without a design per count.

The sequence brackets the part with ``begin()`` and ``end()``: writes of a shim tile's spare register (no hardware reads
it), which aiecc keeps in place in the entry's RunOp. The assembler leaves them out (``find``), and the part with them
unless an item repeats it (``expand``; a ``FusedOperator`` never does). The part finishes its own tasks before it ends:
its tasks carry no token, and it polls their channels until they are idle (``poll_idle``), so its copies rewrite the
same BDs, and the waits after it take the tokens they would take without it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ... import txn
from .bdelide import Run

SPARE = 0x16000  # (a shim tile's NOC module Spare_Reg: written, never read)
BEGIN, END = 0xA51, 0xA52  # (the markers' values: its 16 bits)
MARK = txn.tile_address(0, 0, SPARE)
IDLE_MASK = 0x00780000  # (DMA_MM2S_Status: Task_Queue_Size, Channel_Running)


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
    starts = [p for p, _ in run.ops]
    spans, ops = [], []
    for (b, _), (e, _) in zip(marks[::2], marks[1::2], strict=True):
        spans.append((int(at[b + 6]), int(at[e])))
        ops.append(sum(1 for p in starts if b + 6 <= p < e))
        for p, op in run.ops:
            reg = int(run.words[p + 2]) if op in (txn.OP_WRITE, txn.OP_BLOCKWRITE) else 0
            assert not (b < p < e and txn.address_row(reg) == 1), "a memory-tile write in a repeat region"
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

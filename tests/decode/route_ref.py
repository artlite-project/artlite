"""Host models of the decode cores' MoE routing (``artlite.decode.route``'s kernel): the deal of a union of experts over
the columns, an item's weights per slot, the control packets of a column's items, as the helper core writes them."""

import numpy as np

from artlite import txn
from artlite.decode.route import (
    CID,
    DEAL_ROWS,
    EXPERT_BDS,
    LOCK_CH,
    LOCK_CP,
    LOCK_DONE,
    MAX_ITEMS,
    PACKET_WORDS,
    TASK2_AT,
    _ctl,
    deal_table,
    max_items,
    unit_runs,
)
from artlite.operators.fused.ctrlpkt import parity


def deal(union: list[int], cols: int, items: int = MAX_ITEMS) -> list[list[tuple[int, int, int]]]:
    """The columns' items (expert, first half, last half) of the union's experts (increasing ids), ``items`` a column at
    most: ``artlite.decode.route``'s module docstring."""
    nw, r = divmod(len(union), cols)
    out: list[list[tuple[int, int, int]]] = [[] for _ in range(cols)]
    for i in range(cols * nw):
        out[i % cols].append((union[i], 0, 1))
    for j in range(2 * r):
        out[j % cols].append((union[cols * nw + j // 2], j % 2, j % 2))
    assert all(len(col) <= items for col in out)
    return out


def deal_units(union: list[int], cols: int, work: tuple[int, ...]) -> list[list[tuple[int, int, int]]]:
    """The columns' items (expert, first unit, last unit) of a union of experts cut into units of ``work``, as the kernel
    reads them from ``deal_table``."""
    t, runs, (nw, r) = deal_table(work), unit_runs(len(work)), divmod(len(union), cols)
    whole = max(nw - 2, 0) if r else nw
    out = [[(union[c + cols * q], 0, len(work) - 1) for q in range(whole)] for c in range(cols)]
    if r:
        first = int(t[len(union) - cols])
        for row in t[DEAL_ROWS:].reshape(-1, cols)[first & 63:][:(first >> 6) + 2]:
            for c, x in enumerate(row.tolist()):
                if x != 255:
                    out[c].append((union[cols * whole + (x & 31)], *runs[x >> 5]))
    return out


def item_weights(ids: np.ndarray, w: np.ndarray, e: int) -> np.ndarray:
    """An item's weights per slot (S,): expert e's weight in each slot's top k, else 0."""
    hit = ids == e
    return np.where(hit.any(1), (w * hit).sum(1), 0.0)


def packet_words(items: list[tuple[int, int, int]], *, base: int, stride: int, a_packet: int | None = None,
                 chains: int = 1) -> np.ndarray:
    """The control packets of a column's items (uint32, as the core writes them: ``PACKET_WORDS``; a step of two chains:
    its two tasks, the second at ``TASK2_AT``, ``TASK2_AT + PACKET_WORDS`` words): the halves of item i (k = 2 e + h0 ..
    2 e + h1) at base + k stride, in BD EXPERT_BDS[i % MAX_ITEMS] chained to the next item's of its chain; the unused
    BDs' words zero (never pushed). a_packet: the A stream's packet id, where it is packet-switched."""
    sh = parity(CID)
    n = len(items)
    assert 1 <= n <= max_items(chains)
    out: list[int] = []
    for k in range(chains):
        task = []
        part = items[MAX_ITEMS * k:MAX_ITEMS * (k + 1)]
        for i, bd in enumerate(EXPERT_BDS):
            w = [0] * 8
            if i < len(part):
                e, h0, h1 = part[i]
                a = base + (2 * e + h0) * stride
                w2 = 0 if a_packet is None else txn.bd_packet_bits(a_packet)
                last = i + 1 == len(part)
                w = [(h1 - h0 + 1) * stride // 4, a & 0xFFFFFFFF, (a >> 32) & 0xFFFF | w2, 0, txn.BD_BURST_512B,
                     txn.BD_AXCACHE, 0, txn.BD_VALID | (txn.BD_USE_NEXT | EXPERT_BDS[i + 1] << 27 if not last else 0)
                     | (txn.shim_lock_bits(release=(LOCK_CH, 1)) if chains == 2 and k == 0 and last else 0)]
            reg = txn.SHIM_BD0 + txn.BD_BYTES * bd
            task += [sh, _ctl(reg, 4), *w[:4], sh, _ctl(reg + 16, 4), *w[4:]]
        lk = txn.SHIM_LOCK0 + 16 * LOCK_CP  # (a packet the column does not need: LOCK_CP, 0 then)
        push, done = bool(part), k + 1 == chains or n <= MAX_ITEMS * (k + 1)
        task += [sh, _ctl(txn.QUEUE[txn.MM2S][0], 1), EXPERT_BDS[0]] if push else [sh, _ctl(lk, 1), 0]
        task += [sh, _ctl(txn.SHIM_LOCK0 + 16 * LOCK_DONE, 1), 1] if push and done else [sh, _ctl(lk, 1), 0]
        assert len(task) == PACKET_WORDS
        out += task + [0] * ((TASK2_AT - PACKET_WORDS) if k + 1 < chains else 0)
    return np.array(out, np.uint32)

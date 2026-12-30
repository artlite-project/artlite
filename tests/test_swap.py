"""A design put on the array in a shared hardware context (``artlite.swap``): the transaction and its packets, decoded."""

from collections import defaultdict

import numpy as np

from artlite import txn
from artlite.npu_regs import CORE_CONTROL_RESET, CORE_TILE
from artlite.operators.fused import ctrlpkt
from artlite.swap import Design, swap

CONTROL, LOCK0 = CORE_TILE.control[0], CORE_TILE.locks[0]


def _words(*values: int) -> np.ndarray:
    return np.array(values, np.uint32)


def _writes(packets: np.ndarray) -> list[tuple[int, int]]:
    """The register writes of a tile's control packets: (address, value) in their order."""
    out, at = [], 0
    while at < packets.size:
        head = int(packets[at + 1])
        n = (head >> 20 & 3) + 1
        out += [((head & 0xFFFFF) + 4 * i, int(packets[at + 2 + i])) for i in range(n)]
        at += 2 + n
    return out


def test_swap() -> None:
    """Every core of the context's designs in reset before the packets; each tile quiesced, then the design's writes, then
    its code pages'; a tile that only another design uses quiesced alone; equal streams once in the buffer."""
    rest = txn.Txn()
    rest.write32(txn.tile_address(0, 2, CONTROL), 1)
    new = Design(rest.words()[4:], {(0, 1): [(0x40, _words(1, 2, 3))], (0, 2): [(0x100, _words(7))],
                                    (1, 2): [(0x100, _words(7))]}, turns=True)
    other = Design(_words(), {(0, 2): [(0x200, _words(8))], (2, 3): [(0x200, _words(9))]}, turns=True)
    pages = txn.Txn()
    pages.blockwrite(txn.tile_address(0, 1, 0x80), [5, 6])
    pages.write32(txn.tile_address(0, 2, 0x300), 4)
    s = swap(new, [other, new], pages.words())
    ops = txn.op_offsets(s.words[4:])
    assert (int(s.words[2]), int(s.words[3])) == (len(ops), s.words.nbytes)
    cores = [(0, 2), (1, 2), (2, 3)]
    assert [(int(s.words[4 + p + 2]), int(s.words[4 + p + 4])) for p, _ in ops[:3]] == \
        [(txn.tile_address(c, r, CONTROL), CORE_CONTROL_RESET) for c, r in cores]
    assert int(s.words[4 + ops[-1][0] + 2]) == txn.tile_address(0, 2, CONTROL)  # (the core's enable, at the end)

    base, buf = (1 << 33) + 64, np.zeros(s.nbytes, np.uint8)
    words = s.place(buf, base)
    got: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for p, op in txn.op_offsets(words[4:]):  # (the shim BDs of the packets, in their order)
        reg = int(words[4 + p + 2])
        if op == txn.OP_BLOCKWRITE and reg >> 20 & 0x1F == 0 and txn.SHIM_BD0 <= reg & 0xFFFFF < txn.SHIM_BD0 + 16 * 32:
            n, lo, hi = (int(v) for v in words[4 + p + 4:4 + p + 7])
            stream = buf[(hi << 32 | lo) - base:][:4 * n].view(np.uint32)
            row = {ctrlpkt.ROW_ID[r]: r for r in (1, 2, 3, 4, 5)}[int(stream[0]) & 0x1F]
            got[reg >> 25, row] += _writes(stream)
    mark = {r: (ctrlpkt.MARK[min(r, 2)], ctrlpkt.MARK_VALUE) for r in (1, 2, 3)}
    assert got.keys() == {(0, 1), *cores}
    for (c, r), w in got.items():
        n = len(_quiesced := [(a, int(v[0])) for a, v in ctrlpkt._quiesce(r)])
        assert w[:n] == _quiesced
        assert w[n:] == {(0, 1): [(0x40, 1), (0x44, 2), (0x48, 3), (0x80, 5), (0x84, 6)],
                         (0, 2): [(0x100, 7), (0x300, 4), mark[2]], (1, 2): [(0x100, 7), mark[2]],
                         (2, 3): [(LOCK0, 0), mark[3]]}[c, r]
    streams = [p.tobytes() for _, p in s.packets]
    assert s.nbytes == sum(len(p) for p in set(streams)) < sum(map(len, streams))

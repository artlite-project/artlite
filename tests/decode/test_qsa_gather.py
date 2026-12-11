"""QSA's gather (``decode.qsa_gather``) on the host: the control streams (``qsa_gather_ref.stream``) replayed as the
shim runs them give their entries in order, once, their walks' reads, then LOCK_DONE at DONE, with at most 3 tasks
queued past the one that runs; a chain core's units, whole groups and by pairs; the chain's quarters."""

import numpy as np
import pytest

from artlite import txn
from artlite.decode import attn256 as A1
from artlite.decode import qsa_gather as QG

from . import qsa_gather_ref as QR


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 31, QG.ENTRIES])
def test_stream_replay(n: int) -> None:
    rng = np.random.default_rng(n)
    base, T = 0x8000_1234_5000, A1.OBJ_BYTES
    ents = []
    for _ in range(n):
        a, pkt = 0x8000_0000_0000 + 64 * int(rng.integers(1 << 30)), txn.bd_packet_bits(int(rng.integers(32)))
        if rng.random() < 0.5:
            ents.append((a, 4 * int(rng.integers(1, 1 << 20)), pkt, 0))
        else:  # (two pairs: groups apart, pairs 0 / 1; a group's own pairs)
            dg = int(rng.integers(0, QG.PAIR_GROUPS + 1))
            ents.append((a, T, pkt, A1.OBJS * T * dg + QG.PAIR_BYTES * (int(rng.integers(-1, 2)) if dg else 1)))
    data, rd, lock, most = QR.replay(QR.stream(ents, base, T), base, T)
    assert data == ents and rd == QR.reads(ents, T) and lock == QG.DONE and most <= 3


def test_units() -> None:
    sel = np.zeros((2, 64), np.uint8)
    sel[0, [3, 4, 9]], sel[1, [20, 21, 40]] = 1, 4
    assert QR.units(sel, 0, 32, 31) == [3, 4, 9, 20, 21, 31]
    assert QR.units(sel, 32, 64, 1) == [40]
    assert QR.units(sel, 41, 50, 1) == [41]
    assert QR.units(sel, 0, 32, 31, cap=3) == [3, 4, 5, 6, 7, 8, 9, 20, 21, 31]  # (gaps 4 merged, then 9 and 10 kept)
    assert QR.units(sel, 0, 32, 31, cap=2) == [*range(3, 10), *range(20, 32)]  # (then the gap of 9)


def test_pair_units() -> None:
    sel = np.zeros((2, 300), np.uint8)
    sel[0, [3, 4, 10]], sel[1, 249] = 0x11, 0x11
    sel[0, 6], sel[1, 9], sel[0, 12], sel[1, 200] = 0x02, 0x40, 0x80, 0x01
    e = QR.pair_units(sel, 0, 251, 250)
    # (3, 4 a run; 6's pair 0 with 9's pair 1; 10; 12's pair 1 alone (200 too far); 249; 200's alone before g)
    assert e == [(3, 2), (12, -20), (10, 1), (24, -26), (249, 1), (400, -402), (250, 1)]
    assert QR.vgroups(e) == (8, 250 - 7)
    b = QR.unit_bytes(sel, e)
    assert b[:, 2].tolist() == [0x02, 0x40] and b[:, 4].tolist() == [0x80, 0] and b[:, 6].tolist() == [0, 0x01]
    assert QR.pair_units(sel, 0, 251, 250, far=2) == [(3, 2), (12, -14), (10, 1), (18, -20), (24, -26), (249, 1),
                                                     (400, -402), (250, 1)]
    assert QR.core_entries(sel, 0, 251, 250, cap=5) == QR.runs(QR.units(sel, 0, 251, 250, 5))
    assert QR.core_entries(sel, 0, 251, 250, pairs=False) == QR.runs(QR.units(sel, 0, 251, 250))


def test_split() -> None:
    sel = np.zeros((1, 64), np.uint8)
    sel[0, :8] = 0x11
    assert QR.split(sel, 40, pairs=True) == [0, 2, 4, 6, 41]  # (18 pairs: from pairs 4, 9, 13 on)
    sel[0, 10:18] = 0x01
    assert QR.split(sel, 40, pairs=True) == [0, 3, 6, 13, 41]  # (26 pairs: 6, 13, 19)
    assert QR.split(sel, 40, pairs=False) == [0, 4, 10, 14, 41]  # (17 groups: 4, 8, 12)
    assert QR.split(sel, 40, cap=1, pairs=True) is None
    sel[:] = 0
    sel[0, 0:32:2] = 0x01  # (16 half groups apart: 16 runs, 8 entries by pairs)
    assert QR.split(sel, 40, cap=3, pairs=True) == [0, 8, 18, 26, 41]  # (entries 2, 3, 2, 3: 26 .. 30's halves, g)
    assert QR.split(sel, 40, cap=2, pairs=True) is None
    assert QR.split(sel, 40, cap=4, pairs=False) is None  # (runs 4, 4, 4, 5)

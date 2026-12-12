"""QSA's gather (``decode.qsa_gather``) on the host: the control streams (``qsa_gather_ref.stream``) replayed as the
shim runs them give their entries in order, once, then LOCK_DONE at DONE, with at most 3 tasks queued past the one that
runs; a chain core's units."""

import numpy as np
import pytest

from artlite import txn
from artlite.decode import qsa_gather as QG

from . import qsa_gather_ref as QR


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 31, QG.ENTRIES])
def test_stream_replay(n: int) -> None:
    rng = np.random.default_rng(n)
    base = 0x8000_1234_5000
    ents = [(0x8000_0000_0000 + 64 * int(rng.integers(1 << 30)), 4 * int(rng.integers(1, 1 << 20)),
             txn.bd_packet_bits(int(rng.integers(32)))) for _ in range(n)]
    data, rd, lock, most = QR.replay(QR.stream(ents, base), base)
    assert data == ents and rd == QR.reads(ents) and lock == QG.DONE and most <= 3


def test_units() -> None:
    sel = np.zeros((2, 64), np.uint8)
    sel[0, [3, 4, 9]], sel[1, [20, 21, 40]] = 1, 4
    assert QR.units(sel, 0, 32, 31) == [3, 4, 9, 20, 21, 31]
    assert QR.core_runs(sel, 0, 32, 31) == [(3, 2), (9, 1), (20, 2), (31, 1)]
    assert QR.vgroups(QR.core_runs(sel, 0, 32, 31)) == (6, 26)  # (the last unit at its own group)
    assert QR.units(sel, 32, 64, 1) == [40]
    assert QR.units(sel, 41, 50, 1) == [41]
    assert QR.units(sel, 0, 32, 31, cap=3) == [3, 4, 5, 6, 7, 8, 9, 20, 21, 31]  # (gaps 4 merged, then 9 and 10 kept)
    assert QR.units(sel, 0, 32, 31, cap=2) == [*range(3, 10), *range(20, 32)]  # (then the gap of 9)


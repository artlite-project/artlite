"""The DiT overlay's transactions on the host (artlite.dit.seq.DitSeq): memtile BDs start each task at the iteration
step of the segments' alternation, whether reused or rewritten (the DMA advances a BD's Iteration_Current at each
load, a write sets it)."""

from artlite import txn
from artlite.dit.seq import DitSeq, Task

SEG = {"addr": 0, "nwords": 256, "iteration": (256, 2)}  # (a fill of two alternating segments)


def bd_writes(s: DitSeq, col: int) -> list[tuple[int, int]]:
    """Column col's memtile BD writes so far: (BD id, the Iteration_Current written)."""
    base = txn.tile_address(col, 1, txn.MEM_BD0)
    return [((f["addr"] - base) // 32, f["data"][6] >> txn.MEM_ITER_CURRENT & 63)
            for name, f in txn.decode(s.t.words()) if name == "blockwrite" and 0 <= f["addr"] - base < 32 * txn.MEM_BDS]


def test_iteration_steps() -> None:
    s = DitSeq()
    s.segments(2, 256)
    n = len(bd_writes(s, 0))  # (the dispatch's pinned BDs)
    s.mem(0, txn.S2MM, 4, Task([SEG], repeat=3))
    (b, step), = bd_writes(s, 0)[n:]
    assert step == 0
    s.mem(0, txn.S2MM, 4, Task([SEG], repeat=2))  # (the same alternation: continues at step 1 in the DMA: reused)
    assert bd_writes(s, 0)[n:] == [(b, 0)]
    s.mem(0, txn.S2MM, 4, Task([SEG | {"nwords": 128}]))  # (another BD in it: written at step (3 + 2) % 2)
    assert [w[1] for w in bd_writes(s, 0)[n:]] == [0, 1]
    s.segments(2, 512)  # (new segments: their tasks start at step 0; the first BD stands at step 1 in the DMA)
    s.mem(0, txn.S2MM, 4, Task([SEG]))
    assert [w[1] for w in bd_writes(s, 0)[n:]] == [0, 1, 0]
    s.mem(0, txn.S2MM, 4, Task([SEG]))  # (the BD just written stands at step 1, where this task starts: reused)
    assert len(bd_writes(s, 0)) == n + 3

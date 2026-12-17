"""The expert pool's host side (``artlite.moe.pool``), without the NPU: the LRU of the decode's misses
(``ExpertPool.serve``), a prefill chunk's slots and staging (``stage``), the cuts' reading and rewriting of the
routing's control packets (``Cuts``: the packets ``route.packet_words`` builds, as the helper core writes them) and,
with Qwen4's file, an expert packed into a slot and into the staging area byte for byte the resident image's run."""

from types import SimpleNamespace

import numpy as np
import pytest

from artlite import _native
from artlite.decode.image import _pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe import pool as P
from artlite.moe import route as MR
from artlite.operators.design import COLS
from models.qwen35.image import QwenImage

from ..model_files import require

STRIDE = 4096  # (a half's bytes)
BASE = 0x1_2340_0000  # (the image's device address: above 4 GB, the BDs' high words used)


class Recorded(P.ExpertPool):
    """A pool of a stand-in image (``layers`` of E experts, C slots each, the staging area after them) whose packs are
    recorded, not made."""

    def __init__(self, *, C: int, E: int, layers: tuple[int, ...] = (0, 3)):
        slabs = [SimpleNamespace(layer=L, cols=2 * E, offset=i * 2 * C * STRIDE, col_stride=STRIDE,
                                 blocks=[SimpleNamespace(tensors=(f"blk.{L}.ffn_gate_up_exps.weight",))])
                 for i, L in enumerate(layers)]
        image = SimpleNamespace(pool=C, slabs=slabs, staging=E - C, staging_at=len(layers) * 2 * C * STRIDE,
                                run_bytes=2 * STRIDE)
        super().__init__(image, GGUFFile.__new__(GGUFFile), np.zeros(0, np.uint8), BASE)
        self.done: list[tuple[int, list[tuple[int, int]]]] = []

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True) -> float:
        self.done.append((L, list(experts)))
        return 0.0


def test_serve() -> None:
    """A step's misses go to the empty slots, then to the least recently used ones that the step does not use; each
    layer has its own slots; the packs are the misses at their slots' runs."""
    pool = Recorded(C=4, E=16)
    at = [pool.slot_at(0, s) for s in range(4)]
    assert list(pool.serve(0, np.array([1, 2]))) == [0, 1]
    assert pool.done == [(0, [(1, at[0]), (2, at[1])])]
    assert list(pool.serve(0, np.array([2, 3, 4]))) == [1, 2, 3]
    assert list(pool.serve(0, np.array([5]))) == [0]  # (expert 1's slot: the least recent)
    assert pool.slot[0][1] == -1 and pool.expert[0][0] == 5
    pool.done.clear()
    assert list(pool.serve(0, np.array([1, 5]))) == [1, 0]  # (5 kept; 2, 3, 4 last used together: the first slot)
    assert pool.done == [(0, [(1, at[1])])] and pool.slot[0][2] == -1
    assert list(pool.serve(0, np.array([1, 5]))) == [1, 0] and len(pool.done) == 1  # (all hits: no pack)
    assert list(pool.serve(3, np.array([1]))) == [0]  # (another layer's slots)
    assert pool.done[-1] == (3, [(1, pool.slot_at(3, 0))])
    assert (pool.uses, pool.misses) == (11, 7)
    with pytest.raises(_native.Error, match="slots"):  # (more experts than slots: the overlay refuses such a pool)
        pool.serve(0, np.arange(6, 11))


def test_stage() -> None:
    """A chunk's C most used experts take the slots (ties: the resident ones first, then the lower id), the new ones
    packed into the slots of no wanted expert (empty ones first); the others go to the staging area; the slots' clocks
    follow the counts, so that the decode's first miss replaces the least used."""
    pool = Recorded(C=4, E=16)
    pool.serve(0, np.array([1, 2]))  # (1 in slot 0, 2 in slot 1)
    pool.done.clear()
    counts = np.zeros(16, np.int64)
    counts[[3, 1, 7, 2, 9, 10]] = [5, 3, 3, 1, 1, 1]
    at = pool.stage(0, counts)
    run = [pool.slot_at(0, s) for s in range(4)]
    staging = [pool.img.staging_at + k * pool.img.run_bytes for k in range(2)]
    assert [pool.slot[0][e] for e in (3, 1, 7, 2)] == [2, 0, 3, 1]
    assert list(at[[3, 1, 7, 2, 9, 10]]) == [run[2], run[0], run[3], run[1], *staging]
    assert (at[[0, 4, 5, 6, 8, 11]] == -1).all()
    assert pool.done == [(0, [(3, run[2]), (7, run[3]), (9, staging[0]), (10, staging[1])])]
    assert (pool.slotted, pool.staged) == (2, 2)
    assert list(pool.serve(0, np.array([11]))) == [1]  # (expert 2's slot: the least used of the chunk's four)
    counts[:] = 0
    counts[[12]] = 1  # (fewer experts than slots: one slot taken, the least recent)
    at = pool.stage(0, counts)
    assert pool.slot[0][12] == 3 and at[12] == run[3] and pool.slot[0][7] == -1  # (7: the least used left)


def packets(items: list[list[tuple[int, int, int]]], *, base: int, slots: int) -> np.ndarray:
    """Every column's control packets (uint32, ``packet_words``; a stream's packet bits in the address words)."""
    return [MR.packet_words(c, base=base, stride=STRIDE, a_packet=3, slots=slots) for c in items]


@pytest.mark.parametrize("slots", [4, 8])
def test_cuts(slots: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cut waits until every column's packets are in memory (``begin`` zeroed a header word of each line), makes the
    layer's experts resident (in id order) and rewrites each BD's address to its expert's slot: the packets
    ``packet_words`` builds for the slots in place of the experts. An address outside the layer's experts, or a run
    across two experts, raises; so do packets never written."""
    E, C = 64, 24
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = 640 if slots == 8 else 320
    cp = {0: 1024, 3: 1024 + 2 * COLS * pitch, 5: 0}  # (layer 5: no layer of the pool)
    dev = SimpleNamespace(act=np.zeros(4 * COLS * pitch + 1024, np.uint8))
    dev.view = lambda name: dev.act
    dev.flush_lines = lambda name, offsets: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots)
    assert cuts.layers == [0, 3]
    words = dev.act.view(np.uint32)
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]  # (COLS + 1 experts: one each, the last one's halves on columns 0 and 1)
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    if slots == 8:  # (column 2: a second chain)
        items[2] += [(e, 0, 1) for e in (1, 2, 4, 5, 6)]
    used = sorted({e for c in items for e, _, _ in c})

    def write(L: int, ps: list[np.ndarray]) -> None:
        for c, p in enumerate(ps):
            at = (cp[L] + c * pitch) // 4
            words[at:at + len(p)] = p

    base = BASE + pool.first[3].offset
    write(3, packets(items, base=base, slots=slots))  # (the step before's)
    cuts.begin()
    assert not words[cuts.probe[3]].any()
    write(3, packets(items, base=base, slots=slots))
    cuts.cut(1)
    slot = {e: s for s, e in enumerate(used)}
    want = packets([[(slot[e], h0, h1) for e, h0, h1 in c] for c in items], base=base, slots=slots)
    for c in range(COLS):
        at = (cp[3] + c * pitch) // 4
        assert np.array_equal(words[at:at + len(want[c])], want[c]), c
    assert pool.done == [(3, [(e, pool.slot_at(3, slot[e])) for e in used])]

    bad = [list(c) for c in items]
    bad[4][0] = (E, 0, 1)  # (past the layer's experts)
    cuts.begin()
    write(0, packets(bad, base=BASE, slots=slots))
    with pytest.raises(RuntimeError, match="halves"):
        cuts.cut(0)
    bad[4][0] = (U[4], 1, 2)  # (expert U[4]'s second half and the next one's first)
    cuts.begin()
    write(0, packets(bad, base=BASE, slots=slots))
    with pytest.raises(RuntimeError, match="halves"):
        cuts.cut(0)
    monkeypatch.setattr(P, "POLL_S", 0.01)
    cuts.begin()
    write(0, packets(items[:COLS - 1], base=BASE, slots=slots))  # (the last column's packets never written)
    with pytest.raises(RuntimeError, match="not written"):
        cuts.cut(0)


def test_place() -> None:
    """Qwen4's experts packed into slots and into the staging area of a pooled image (``ExpertPool.pack``) are the
    resident image's runs of them, byte for byte, and touch nothing around; the pooled image is the resident one less
    E - C experts' runs a layer, plus the staging area of E - C runs."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    full, pooled = QwenImage(g, cfg, mtp=False), QwenImage(g, cfg, mtp=False, pool=128)
    E, C = cfg.n_experts, 128
    runs = [2 * r.col_stride for r in full.slabs if r is next(s for s in full.slabs if s.layer == r.layer)]
    assert pooled.run_bytes == max(runs) and pooled.staging == E - C
    assert full.nbytes - pooled.nbytes == (E - C) * sum(runs) - (E - C) * pooled.run_bytes
    out = np.zeros(pooled.nbytes, np.uint8)  # (lazily allocated: the packs touch a few MB)
    pool = P.ExpertPool(pooled, g, out, 0)
    for L in (pool.layers[0], pool.layers[-1]):
        first = next(r for r in full.slabs if r.layer == L)
        lo = first.offset
        hi = max(r.offset + r.cols * r.col_stride for r in full.slabs if r.layer == L)
        blocks = [(*x[:8], x[8] - lo, *x[9:]) for r in full.slabs if r.layer == L for b in r.blocks
                  for x in full._native_blocks(r, b)]
        resident = np.zeros(hi - lo, np.uint8)
        _pack_tiles(resident, blocks)
        n = 2 * first.col_stride
        staging = pooled.staging_at + 5 * pooled.run_bytes
        places = [(17, pool.slot_at(L, 3)), (200, pool.slot_at(L, C - 1)), (9, staging)]
        pool.pack(L, places[:1])
        pool.pack(L, places[1:], few=False)
        for e, at in places:
            assert np.array_equal(out[at:at + n], resident[e * n:(e + 1) * n]), (L, e)
            assert out[at:at + n].any()
            assert not out[at - 64:at].any() and not out[at + n:at + n + 64].any()

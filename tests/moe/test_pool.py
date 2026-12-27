"""The expert pool's host side (``artlite.moe.pool``), without the NPU: the LRU of the decode's misses (through the steps'
mailbox: ``routed``), a prefill chunk's experts through the ring and the slots after it (``chunk``, ``route``,
``finish``) and, with Qwen4's file, an expert packed into a slot and into the ring byte for byte the resident image's
run."""

import threading

import numpy as np
import pytest

from artlite import _native
from artlite.decode.image import pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from artlite.moe import pool as P
from models.qwen35.image import QwenImage

from ..model_files import require
from .routed import STRIDE, Recorded, Routed


def test_serve() -> None:
    """A single-layer pool's misses go to empty slots, then S3-FIFO evicts cold one-hit entries ahead of recurring
    ones while keeping the current step's experts; more experts than group slots fails."""
    pool = Recorded(C=4, E=16, layers=(0,))
    serve = Routed(pool).serve
    at = [pool.slot_at(0, s) for s in range(4)]
    assert serve(0, [1, 2]) == [0, 1]
    assert pool.done == [(0, [(1, at[0]), (2, at[1])])]
    assert serve(0, [2, 3, 4]) == [1, 2, 3]  # (2 gets a hit -> freq=1; 1, 3, 4 have freq=0)
    assert serve(0, [5]) == [0]  # (expert 1 is oldest with freq=0 -> evicted to ghost)
    assert pool.slot[0][1] == -1 and 5 in pool.experts(0)
    pool.done.clear()
    # (5 pinned by this step, 2 promoted to main on freq=1 -> 3 (oldest freq=0) evicted; 1 re-enters from ghost)
    assert serve(0, [1, 5]) == [2, 0]
    assert pool.done == [(0, [(1, at[2])])] and pool.slot[0][3] == -1 and pool.slot[0][2] == 1
    assert serve(0, [1, 5]) == [2, 0] and len(pool.done) == 1  # (all hits: no pack)
    assert (pool.uses, pool.misses) == (10, 6)
    with pytest.raises(_native.Error, match="slots"):  # (more experts than group slots)
        serve(0, list(range(6, 11)))


def test_shared_pool_and_rebalance() -> None:
    """Equal-stride layers share their G = len(layers) * C slots: a high-entropy layer borrows slots from a low-entropy
    layer during decode, and a subsequent prefill chunk rebalances back to <= C per layer so the E - C ring never
    overflows."""
    pool = Recorded(C=4, E=16, layers=(0, 3))
    r = Routed(pool)
    # Layer 0 fills its 4 home slots (0..3) and hits them twice so they promote to main.
    assert r.serve(0, [0, 1, 2, 3]) == [0, 1, 2, 3]
    assert r.serve(0, [0, 1, 2, 3]) == [0, 1, 2, 3]
    # Layer 3 only needs 2 experts (home slots 4, 5); slots 6, 7 stay free for layer 0 to borrow!
    assert r.serve(3, [10, 11]) == [4, 5]
    assert r.serve(0, [4, 5]) == [6, 7]  # (layer 0 now holds 6 experts across both slabs!)
    assert sorted(pool.experts(0)) == [0, 1, 2, 3, 4, 5] and sorted(pool.experts(3)) == [10, 11]
    # A short follow-up prompt preserves borrowed slots (even when layer 3 owns < C slots and routes to > len(my) experts).
    pool.chunk([0, 3], P.AHEAD_TOKENS - 1)
    s0, s3 = np.zeros(16, np.int64), np.zeros(16, np.int64)
    s0[[0, 1, 4]] = 1
    s3[[10, 11, 12, 13]] = [1, 1, 5, 4]
    pool.route(0, s0)
    pool.ready()
    pool.route(3, s3)
    pool.ready()
    pool.finish()
    pool.settle()
    assert len(pool.experts(0)) == 6 and sorted(pool.experts(3)) == [12, 13]
    # A long prefill chunk rebalances layer 0 down to 4 slots and fills layer 3 up to 4 without overflowing E - C ring.
    pool.done.clear()
    pool.chunk([0, 3], 4096)
    pool.settle()
    assert len(pool.experts(0)) == 4 and len(pool.experts(3)) == 4
    c0, c3 = np.ones(16, np.int64), np.ones(16, np.int64)
    pool.route(0, c0)
    pool.ready()
    pool.route(3, c3)
    pool.ready()
    pool.finish()
    pool.settle()
    assert len(pool.experts(0)) == 4 and len(pool.experts(3)) == 4


def test_ring() -> None:
    """A chunk's visits pack every expert the slots do not hold into the ring's half of the visit (in id order; a layer
    never filled: its empty slots take the lowest ids first), two visits ahead of the routing; once a visit's experts
    have run, its slots take its C most used (ties: the resident ones first, then the lower id), copied from the ring
    into the slots of no wanted expert (empty ones first, then the least recently used), and their clocks follow the
    counts, so that the decode's first miss replaces the least used."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    Routed(pool).serve(0, [1, 2])  # (layer 0: 1 in slot 0, 2 in slot 1; layer 3 empty)
    pool.done.clear()
    run = {L: [pool.slot_at(L, pool.home_slot(L, s)) for s in range(C)] for L in (0, 3)}
    ring = [[pool.img.staging_at + (h * (E - C) + i) * pool.img.run_bytes for i in range(E - C)] for h in (0, 1)]
    pool.chunk([0, 3], 4096)
    pool.settle()
    rest0 = [e for e in range(E) if e not in (1, 2, 0, 3)]
    assert pool.done == [(0, [(0, run[0][2]), (3, run[0][3]), *zip(rest0, ring[0])]),
                         (3, [*((e, run[3][e]) for e in range(C)), *zip(range(C, E), ring[1])])]
    counts = np.zeros(E, np.int64)
    counts[[3, 1, 7, 2, 9, 10]] = [5, 3, 3, 1, 1, 1]
    at = pool.route(0, counts)
    pool.ready()
    assert list(at[[1, 2, 0, 3]]) == run[0] and list(at[rest0]) == ring[0]
    assert pool.copied == []  # (visit 0's experts have not run yet)
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    at3 = pool.route(3, c3)  # (visit 0 settles: 7 takes expert 0's slot, the one wanted expert not resident)
    assert list(at3[:C]) == run[3] and at3[5] == ring[1][1]
    pool.finish()  # (visit 1 settles: 5 and 6 take the slots of the lowest clocks, 0 and 1)
    pool.settle()
    n = 2 * STRIDE
    assert pool.copied == [[(run[0][2], ring[0][rest0.index(7)], n)], [(run[3][0], ring[1][1], n),
                                                                        (run[3][1], ring[1][2], n)]]
    assert [pool.slot[0][e] for e in (3, 1, 7, 2)] == [3, 0, 2, 1] and pool.slot[0][0] == -1
    assert [pool.slot[3][e] for e in (5, 6)] == [pool.home_slot(3, 0), pool.home_slot(3, 1)]
    assert pool.slot[3][2] == pool.home_slot(3, 2)
    pool.done.clear()
    pool.chunk([0, 3], 4096)  # (the next chunk's ring: what the slots now leave out)
    pool.settle()
    assert pool.done[0] == (0, list(zip([e for e in range(E) if e not in (1, 2, 7, 3)], ring[0])))
    pool.route(0, counts)
    pool.route(3, c3)
    pool.finish()
    pool.done.clear()
    # (shared group: layer 3's two unused slots (home 2, 3: clock 0) go before layer 0's least-used slot 1)
    assert Routed(pool).serve(0, [11]) == [pool.home_slot(3, 2)]
    assert pool.done == [(0, [(11, run[3][2])])]
    pool.done.clear()
    assert Routed(pool).serve(0, [12, 13]) == [pool.home_slot(3, 3), 1]
    assert pool.done == [(0, [(12, run[3][3]), (13, run[0][1])])]


def test_ring_routed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A visit's packs ahead run in batches: a job that starts once the visit's routing is known takes all that are
    left, only the experts it uses besides the empty slots' fills; one that starts before packs its batch."""
    monkeypatch.setattr(P, "STAGE_BATCH", 4)
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    Routed(pool).serve(0, [1, 2])  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
    pool.done.clear()
    gate = threading.Event()
    pool._submit(lambda: gate.wait() and 0.0)  # (the worker held until the routing is known)
    pool.chunk([0, 3], 4096)
    counts = np.zeros(E, np.int64)
    counts[[1, 5, 9, 15]] = 1
    at = pool.route(0, counts)
    gate.set()
    pool.settle()
    rest0 = [e for e in range(E) if e not in (1, 2, 0, 3)]
    ring = [pool.img.staging_at + i * pool.img.run_bytes for i in range(E - C)]
    assert list(at[rest0]) == ring
    assert pool.done[0] == (0, [(0, pool.slot_at(0, 2)), (3, pool.slot_at(0, 3)), (5, ring[1]),
                                (9, ring[rest0.index(9)]), (15, ring[-1])])
    assert [(L, len(p)) for L, p in pool.done[1:]] == [(3, 4)] * 4  # (visit 1: not routed yet)
    assert pool.staged == 3 + E - C
    pool.route(3, counts)
    pool.finish()
    pool.settle()


def test_ring_group() -> None:
    """A group's chunks route each visit once per chunk (``chunk``'s ``routings``): its experts packed once, the same
    runs for every chunk, its slots settled at the next visit's first routing to the most used of the counts' sum."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.chunk([0, 3], 4096, routings=2)
    pool.settle()
    assert [(L, len(p)) for L, p in pool.done] == [(0, E), (3, E)]  # (each visit's experts: empty slots, the ring)
    a, b = np.zeros(E, np.int64), np.zeros(E, np.int64)
    a[[4, 5, 6, 7, 8]] = [9, 1, 1, 1, 1]
    b[[5, 6, 7, 9]] = [3, 3, 3, 9]
    at = pool.route(0, a)
    pool.ready()
    assert list(pool.route(0, b)) == list(at) and pool.copied == []  # (the visit's second chunk: no settling yet)
    pool.ready()
    pool.route(3, a)  # (visit 0 settles to the sum's most used: 9 and 4 (9 each), then 5, 6, 7 tie at 4: 5, 6)
    pool.route(3, b)
    pool.finish()
    pool.settle()
    assert sorted(pool.experts(0)) == [4, 5, 6, 9] and len(pool.done) == 2
    with pytest.raises(AssertionError):  # (a visit's routings: each chunk of the group, the layers in order)
        pool.route(0, a)


def test_ring_short() -> None:
    """A short chunk packs each visit's experts at its routing, only those it uses: the empty slots take them first,
    the others go to the ring; its slots settle as a long chunk's."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    Routed(pool).serve(0, [1, 2])  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
    pool.done.clear()
    pool.chunk([0, 3], P.AHEAD_TOKENS - 1)
    pool.settle()
    assert pool.done == []
    counts = np.zeros(E, np.int64)
    counts[[1, 5, 9, 15]] = 1
    at = pool.route(0, counts)
    pool.ready()
    rest0 = [e for e in range(E) if e not in (1, 2, 5, 9)]
    ring = [pool.img.staging_at + i * pool.img.run_bytes for i in range(E - C)]
    assert pool.done == [(0, [(5, pool.slot_at(0, 2)), (9, pool.slot_at(0, 3)), (15, ring[rest0.index(15)])])]
    assert at[15] == ring[rest0.index(15)] and pool.staged == 1
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    pool.route(3, c3)  # (visit 0 settles: 15 takes expert 2's slot)
    pool.ready()
    assert pool.done[1] == (3, [(5, pool.slot_at(3, pool.home_slot(3, 0))),
                                (6, pool.slot_at(3, pool.home_slot(3, 1)))])
    pool.finish()
    pool.settle()
    assert pool.copied == [[(pool.slot_at(0, 1), ring[rest0.index(15)], 2 * STRIDE)]]
    assert [pool.slot[0][e] for e in (1, 15, 5, 9)] == [0, 1, 2, 3] and len(pool.experts(3)) == 2


@pytest.mark.parametrize("reads", ["mapped", "direct", "steps"])
def test_place(reads: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen4's experts packed into slots and into the ring of a pooled image (``ExpertPool.pack``) are the resident
    image's runs of them, byte for byte, and touch nothing around, read through the file's mapping or past the page
    cache (``_Reads``: a batch of more than ``BATCH`` experts, adjacent ones in one read, the next batch's read ahead;
    steps: a decode step's misses read through the page cache, ``_Reads.steps``); the pooled image is the resident one
    less E - C experts' runs a layer, plus the ring of 2 (E - C) runs."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    full, pooled = QwenImage(g, cfg, mtp=False), QwenImage(g, cfg, mtp=False, pool=128)
    E, C = cfg.n_experts, 128
    runs = [2 * r.col_stride for r in full.slabs if r is next(s for s in full.slabs if s.layer == r.layer)]
    assert pooled.run_bytes == max(runs) and pooled.staging == 2 * (E - C)
    assert full.nbytes - pooled.nbytes == (E - C) * sum(runs) - 2 * (E - C) * pooled.run_bytes
    out = np.zeros(pooled.nbytes, np.uint8)  # (lazily allocated: the packs touch a few MB)
    monkeypatch.setenv("ARTLITE_DIRECT_IO", "0" if reads == "mapped" else "1")
    pool = P.ExpertPool(pooled, g, out, 0)
    assert (pool.reads is not None) == (reads != "mapped")
    if reads == "steps":
        assert pool.reads is not None
        pool.reads.steps = _native.FileReads([p for p, _ in g.files], False, P.READ_THREADS)
    for L in (pool.layers[0], pool.layers[-1]):
        first = next(r for r in full.slabs if r.layer == L)
        lo = first.offset
        hi = max(r.offset + r.cols * r.col_stride for r in full.slabs if r.layer == L)
        blocks = [(*x[:8], x[8] - lo, *x[9:]) for r in full.slabs if r.layer == L for b in r.blocks
                  for x in full._native_blocks(r, b)]
        resident = np.zeros(hi - lo, np.uint8)
        pack_tiles(resident, blocks)
        n = 2 * first.col_stride
        staging = pooled.staging_at + 5 * pooled.run_bytes
        places = [(17, pool.slot_at(L, pool.home_slot(L, 3))), (200, pool.slot_at(L, pool.home_slot(L, C - 1))),
                  (9, staging), (10, pool.slot_at(L, pool.home_slot(L, 5))),
                  (125, pool.slot_at(L, pool.home_slot(L, 7)))]
        batch = [(e, staging + (2 + 2 * k) * pooled.run_bytes) for k, e in enumerate([*range(30, 47), 60, 62, 255])]
        pool.pack(L, places[:1], step=True)
        pool.pack(L, places[2:], step=True)
        pool.pack(L, places[1:2], few=False, ahead=(L, [e for e, _ in batch[:P._Reads.BATCH]]))
        pool.pack(L, batch, few=False)
        places += batch
        for e, at in places:
            assert np.array_equal(out[at:at + n], resident[e * n:(e + 1) * n]), (L, e)
            assert out[at:at + n].any()
            assert not out[at - 64:at].any() and not out[at + n:at + n + 64].any()


def test_asked_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packs through the mapping ask for their experts' pages ahead, in each of the layer's tensors: a decode step's
    misses once an expert, and again after a pack as slow as the disk (the file cache lost them); a long prompt's visit all
    it packs, a batch before each pack."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    pooled = QwenImage(g, QwenConfig.from_gguf(g), mtp=False, pool=128)
    monkeypatch.setenv("ARTLITE_DIRECT_IO", "0")
    pool = P.ExpertPool(pooled, g, np.zeros(0, np.uint8), 0)
    log: list[tuple[str, list[int]]] = []  # (a tensor's asked experts; "pack", the packed ones)
    monkeypatch.setattr(pooled, "place", lambda blocks, experts: [e for e, _ in experts])
    monkeypatch.setattr(P, "pack_tiles", lambda out, experts, **kw: log.append(("pack", experts)))
    monkeypatch.setattr(g, "willneed", lambda name, parts, of: log.append((name, parts)))
    monkeypatch.setattr(P, "COLD_RATE", 1.0)  # (no pack slow)
    L = pool.layers[1]
    names = sorted({t for r in pooled.slabs if r.layer == L for b in r.blocks for t in b.tensors})

    def step(experts: list[int]) -> list[tuple[str, list[int]]]:
        log.clear()
        pool.pack(L, [(e, 0) for e in experts], step=True)
        assert log[-1] == ("pack", experts)
        return log[:-1]

    assert len(names) > 1 and step([3, 9]) == [(n, [3, 9]) for n in names]
    assert step([9, 4]) == [(n, [4]) for n in names] and step([3, 4]) == []
    for experts in (range(pool.E), range(pool.C, pool.E)):  # (a pool never filled, one whose slots the first visit filled)
        log.clear()
        pool.chunk([L, pool.layers[2]], P.AHEAD_TOKENS)
        pool.settle()
        B, ids = P.STAGE_BATCH, list(experts)
        batches = [ids[i:i + B] for i in range(0, len(ids), B)]
        packs = [k for k, (n, _) in enumerate(log) if n == "pack"][:len(batches)]
        assert [log[k][1] for k in packs] == batches
        for i, k in enumerate(packs):  # (asked before batch i's pack: the batches up to the next one, each once)
            for n in names:
                assert [e for m, es in log[:k] if m == n for e in es] == ids[:(i + 2) * B], (i, n)
    assert step([200]) == []
    monkeypatch.setattr(P, "COLD_RATE", float("inf"))  # (every pack slow)
    assert step([201]) == []
    assert not any(asked.any() for asked in pool._asked.values())


def test_fit_slots() -> None:
    """``fit_slots`` gives the most slots whose pooled image fits beside the session's need: the resident image's E
    where it fits, C for exactly the room of the image of C, C - 1 for a byte less, ValueError below the least; with
    the MTP block's image (``others``: its pool of the same C, no ring) the same for the room of both."""
    from models.qwen35.draft import DraftImage, mtp_config

    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    full, need, E = QwenImage(g, cfg, mtp=False), 3 << 30, cfg.n_experts
    dc = mtp_config(g)
    draft = lambda C: DraftImage(g, dc, layers=[dc.num_hidden_layers - 1], pool=C)
    assert P.fit_slots(full, need, full.nbytes + need, 32) == E
    for C in (200, 64):
        room = QwenImage(g, cfg, mtp=False, pool=C).nbytes + need
        assert P.fit_slots(full, need, room, 32) == C
        assert P.fit_slots(full, need, room - 1, 32) == C - 1
        room += draft(C).nbytes
        assert P.fit_slots(full, need, room, 32, others=(draft(0),)) == C
        assert P.fit_slots(full, need, room - 1, 32, others=(draft(0),)) == C - 1
    with pytest.raises(ValueError, match="an expert pool of 32 experts a layer takes"):
        P.fit_slots(full, need, QwenImage(g, cfg, mtp=False, pool=32).nbytes + need - 1, 32)


def test_direct_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """``direct_reads`` (auto): the page cache where the free memory holds 1.2 times the file's experts; direct reads
    for a prompt's staging where it does not, a decode step's misses through the page cache while it holds 1.2 times
    those that no slot holds, direct ones below; ``ARTLITE_DIRECT_IO`` 1 and 0 set both."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    pooled, E, C = QwenImage(g, cfg, mtp=False, pool=128), cfg.n_experts, 128
    experts = sum(g.tensor_info[t][3] for t in {t for r in pooled.slabs for b in r.blocks for t in b.tensors})
    monkeypatch.delenv("ARTLITE_DIRECT_IO", raising=False)
    whole, rest = experts / P.DIRECT_ROOM, experts * (E - C) / E / P.DIRECT_ROOM  # (the bounds: a byte each side)
    for free, want in ((whole + 1, (False, False)), (whole - 1, (True, False)), (rest + 1, (True, False)),
                       (rest - 1, (True, True))):
        monkeypatch.setattr(P.portable, "available_memory", lambda free=int(free): free)
        assert P.direct_reads(pooled, g) == want, (free, experts)
    for mode, want in (("1", (True, True)), ("0", (False, False))):
        monkeypatch.setenv("ARTLITE_DIRECT_IO", mode)
        assert P.direct_reads(pooled, g) == want

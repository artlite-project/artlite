"""The expert pool's host side (``artlite.moe.pool``), without the NPU: the slots of the decode's misses (through the
steps' mailbox: ``routed``), a prefill chunk's experts through the ring and the slots after it (``chunk``, ``route``,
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
from .routed import STRIDE, Recorded, Routed, held


def test_serve() -> None:
    """A step's misses go to the empty slots, then to those of the lowest scores, any layer's, that the step's layer does
    not use: a layer's experts lose ``DECAY`` with each of its steps and gain 1 with each use (a layer that comes later in
    the step before its own: its experts of one use score higher than an earlier layer's); the packs are the misses at
    their slots' runs."""
    pool = Recorded(C=2, E=16)
    serve = Routed(pool).serve
    at = [pool.slot_at(0, s) for s in range(4)]
    assert at == [2 * STRIDE * s for s in range(4)] and at[2] == pool.first[3].offset
    assert serve(0, [1, 2]) == [0, 1] and serve(3, [1]) == [2] and serve(0, [2, 3]) == [1, 3]
    assert pool.done == [(0, [(1, at[0]), (2, at[1])]), (3, [(1, at[2])]), (0, [(3, at[3])])]
    d = P.DECAY
    assert np.allclose(pool.row[0][0].score[:, 1:4], [[d, 1 + d, 1], [1, 0, 0]])
    assert serve(3, [2]) == [0] and pool.slot[0][1] == -1  # (layer 0's expert 1 and layer 3's: d each, the lower slot)
    assert serve(0, [3, 4]) == [3, 2] and held(pool, 3) == {2: 0}  # (layer 3's expert 1, used as often as 2 of layer 0,
    # but once)
    pool.done.clear()
    assert serve(0, [3, 4]) == [3, 2] and not pool.done  # (all hits: no pack)
    assert serve(3, [5]) == [0]  # (its own expert 2: d; layer 0's expert 2, used twice: (1 + d) d^2)
    assert serve(3, [2, 6, 7]) == [0, 1, 2] and held(pool, 0) == {3: 3}
    assert (pool.uses, pool.misses) == (14, 10)
    with pytest.raises(_native.Error, match="slots"):  # (more experts than slots: the overlay refuses such a pool)
        serve(0, list(range(5, 10)))


def test_groups() -> None:
    """Layers whose experts take the same bytes share their slots; the others keep theirs."""
    pool = Recorded(C=2, E=16, layers=(0, 1, 2, 5), large=(1, 5))
    assert [g.layers for g in pool.groups] == [[0, 2], [1, 5]]
    serve = Routed(pool).serve
    assert serve(1, [1, 2, 3]) == [0, 1, 2] and serve(0, [1, 2]) == [0, 1] and serve(5, [4, 5]) == [3, 0]
    ends = [pool.first[L].offset for L in (0, 1, 2, 5)]
    assert ends == [0, 4 * STRIDE, 12 * STRIDE, 16 * STRIDE]
    assert pool.done == [(1, [(1, ends[1]), (2, ends[1] + 4 * STRIDE), (3, ends[3])]), (0, [(1, 0), (2, 2 * STRIDE)]),
                         (5, [(4, ends[3] + 4 * STRIDE), (5, ends[1])])]
    assert held(pool, 1) == {2: 1, 3: 2} and held(pool, 2) == {}


def test_ring() -> None:
    """A chunk's visits pack every expert the slots do not hold into the ring's half of the visit (in id order; the empty
    slots take the lowest ids first), two visits ahead of the routing; once a visit's experts have run, its layer's slots
    take its experts of the highest scores (after a chunk of many tokens its most used; ties: the resident ones first,
    then the lower id), copied from the ring, so that the decode's first miss replaces the least used."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    Routed(pool).serve(0, [1, 2])  # (layer 0: 1 in slot 0, 2 in slot 1; layer 3 empty)
    pool.done.clear()
    run = [pool.slot_at(0, s) for s in range(2 * C)]
    ring = [[pool.img.staging_at + (h * (E - C) + i) * pool.img.run_bytes for i in range(E - C)] for h in (0, 1)]
    pool.chunk([0, 3], 4096)
    pool.settle()
    rest0 = [e for e in range(E) if e not in (1, 2, 0, 3)]
    assert pool.done == [(0, [(0, run[2]), (3, run[3]), *zip(rest0, ring[0])]),
                         (3, [*((e, run[C + e]) for e in range(C)), *zip(range(C, E), ring[1])])]
    counts = np.zeros(E, np.int64)
    counts[[3, 1, 7, 2, 9, 10]] = [5, 3, 3, 1, 1, 1]
    at = pool.route(0, counts)
    pool.ready()
    assert list(at[[1, 2, 0, 3]]) == run[:C] and list(at[rest0]) == ring[0]
    assert pool.copied == []  # (visit 0's experts have not run yet)
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    at3 = pool.route(3, c3)  # (visit 0 settles: 7 takes expert 0's slot, the one resident expert not wanted)
    assert list(at3[:C]) == run[C:] and at3[5] == ring[1][1]
    pool.finish()  # (visit 1 settles: 5 and 6 take the slots of two experts of no use)
    pool.settle()
    n = 2 * STRIDE
    assert held(pool, 0) == {3: 3, 1: 0, 7: 2, 2: 1} and held(pool, 3) == {0: C, 1: C + 1, 5: C + 2, 6: C + 3}
    assert pool.copied == [[(run[2], ring[0][rest0.index(7)], n)],
                           [(run[C + 2], ring[1][1], n), (run[C + 3], ring[1][2], n)]]
    score = pool.row[0][0].score
    assert np.allclose(score[0, [3, 1, 7, 2]], np.array([5, 3, 3, 1]) / 4096 / (1 - P.DECAY)) and not score[1, :5].any()
    pool.done.clear()
    pool.chunk([0, 3], 4096)  # (the next chunk's ring: what the slots now leave out)
    pool.settle()
    assert pool.done[0] == (0, list(zip([e for e in range(E) if e not in (1, 2, 7, 3)], ring[0])))
    pool.route(0, counts)
    pool.route(3, c3)
    pool.finish()
    pool.done.clear()
    serve = Routed(pool).serve
    assert serve(0, [11, 12, 13]) == [C, C + 1, 1]  # (layer 3's two of no use, then expert 2, the least used of all)
    assert pool.done == [(0, [(11, run[C]), (12, run[C + 1]), (13, run[1])])]


def test_failed_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A read of the file that fails in a batch of a visit's packs, not its last: the batches after it do not run, the host
    gets its error before the experts' GEMMs and no slot claims an expert; the next chunk packs them all."""
    E = 16
    monkeypatch.setattr(P, "STAGE_BATCH", 4)
    pool = Recorded(C=4, E=E)
    pack, counts = pool.pack, np.ones(E, np.int64)

    def fail(L: int, experts: list[tuple[int, int]], **kw: object) -> float:
        if len(pool.done) == 1:
            raise OSError("a failed read")
        return pack(L, experts, **kw)

    monkeypatch.setattr(pool, "pack", fail)
    pool.chunk([0, 3], 4096)
    pool.route(0, counts)
    with pytest.raises(OSError, match="a failed read"):
        pool.ready()
    assert len(pool.done) == 1 and held(pool, 0) == held(pool, 3) == {}
    monkeypatch.setattr(pool, "pack", pack)
    pool.done.clear()
    pool.chunk([0, 3], 4096)
    for L in (0, 3):
        pool.route(L, counts)
        pool.ready()
    pool.finish()
    pool.settle()
    assert all(sorted(e for M, experts in pool.done if M == L for e, _ in experts) == list(range(E)) for L in (0, 3))


def test_share() -> None:
    """Layers that the decode left more slots than C give those of their lowest scores back before a long chunk, whose
    visits fill up the others to C; a short chunk leaves every layer what it holds, and takes slots from the others only
    for experts that the ring's half has no run for."""
    E, C = 16, 10
    pool = Recorded(C=C, E=E)
    serve = Routed(pool).serve
    serve(0, [3])
    serve(0, list(range(14)))
    serve(3, list(range(6)))
    serve(0, [4, 5, 6])
    assert (len(held(pool, 0)), len(held(pool, 3))) == (14, 6)
    pool.done.clear()
    ring = [[pool.img.staging_at + (h * (E - C) + i) * pool.img.run_bytes for i in range(E - C)] for h in (0, 1)]
    a, b = np.zeros(E, np.int64), np.zeros(E, np.int64)
    a[[1, 14]] = [2, 1]
    b[4:] = 1
    pool.chunk([0, 3], 20)
    at = pool.route(0, a)
    pool.ready()
    before = held(pool, 0)
    assert pool.done == [(0, [(14, ring[0][0])])] and at[1] == pool.slot_at(0, before[1])
    at = pool.route(3, b)  # (10 of its 12 experts in no slot: 6 in the ring, 4 in slots of layer 0's lowest scores)
    pool.ready()
    assert (len(held(pool, 0)), len(held(pool, 3))) == (10, 10) and held(pool, 3).keys() == set(range(10))
    assert {3, 4, 5, 6, 1, 14} <= held(pool, 0).keys()  # (visit 0 settled first: 14 used once in it, 1 twice)
    slots = [(e, pool.slot_at(3, held(pool, 3)[e])) for e in range(6, 10)]
    assert pool.done[1] == (3, [*slots, *zip(range(10, 16), ring[1])])
    pool.finish()
    pool.settle()
    serve(0, [*range(4), *range(8, 14)])
    serve(0, list(range(4, 14)))
    n0, n3 = len(held(pool, 0)), len(held(pool, 3))
    assert n0 > C and n0 + n3 == 2 * C
    low = sorted(held(pool, 0), key=lambda e: pool.row[0][0].score[0, e])[:n0 - C]
    pool.done.clear()
    pool.chunk([0, 3], P.AHEAD_TOKENS)
    pool.settle()
    assert (len(held(pool, 0)), len(held(pool, 3))) == (C, C) and not set(low) & held(pool, 0).keys()
    assert [len(p) for _, p in pool.done] == [E - C, E - n3]
    ones = np.ones(E, np.int64)
    for L in (0, 3):
        pool.route(L, ones)
    pool.finish()
    pool.settle()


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
    """A group's chunks route each visit once per chunk (``chunk``): its experts packed once, the same
    runs for every chunk, its slots settled at the next visit's first routing to the most used of the counts' sum."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.chunk([0, 3], 4096, 4096)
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
    assert sorted(held(pool, 0)) == [4, 5, 6, 9] and len(pool.done) == 2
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
    ring = pool.img.staging_at
    assert pool.done == [(0, [(5, pool.slot_at(0, 2)), (9, pool.slot_at(0, 3)), (15, ring)])]
    assert at[15] == ring and pool.staged == 1
    c3 = np.zeros(E, np.int64)
    c3[[5, 6]] = [2, 1]
    pool.route(3, c3)  # (visit 0 settles: 15 takes expert 2's slot)
    pool.ready()
    assert pool.done[1] == (3, [(5, pool.slot_at(3, C)), (6, pool.slot_at(3, C + 1))])
    pool.finish()
    pool.settle()
    assert pool.copied == [[(pool.slot_at(0, 1), ring, 2 * STRIDE)]]
    assert held(pool, 0) == {1: 0, 15: 1, 5: 2, 9: 3} and held(pool, 3) == {5: C, 6: C + 1}


def test_short_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short chunk's experts are read as a decode step's misses (``read_modes``' second way), a long one's are not."""
    pool = Recorded(C=4, E=16)
    ways: list[bool] = []
    monkeypatch.setattr(pool, "pack", lambda L, experts, *, step=False, **kw: ways.append(step) or 0.0)
    counts = np.ones(16, np.int64)
    for tokens, want in ((P.AHEAD_TOKENS - 1, True), (P.AHEAD_TOKENS, False)):
        ways.clear()
        pool.chunk([0, 3], tokens)
        for L in (0, 3):
            pool.route(L, counts)
            pool.ready()
        pool.finish()
        pool.settle()
        assert set(ways) == {want}


@pytest.mark.parametrize("prompt, step", [(P.MAPPED, P.MAPPED), (P.DIRECT, P.DIRECT), (P.CACHED, P.CACHED),
                                          (P.DIRECT, P.CACHED)])
def test_place(prompt: str, step: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen4's experts packed into slots and into the ring of a pooled image (``ExpertPool.pack``) are the resident
    image's runs of them, byte for byte, and touch nothing around, in every way of reading them (``read_modes``: a
    prompt's, a decode step's; ``_Reads``: a batch of more than ``BATCH`` experts, adjacent ones in one read, the next
    batch's read ahead, used or not); the pooled image is the resident one less E - C experts' runs a layer, plus the ring
    of 2 (E - C) runs."""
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
    monkeypatch.setattr(P, "read_modes", lambda image, gguf: (prompt, step))
    pool = P.ExpertPool(pooled, g, out, 0)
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
        places = [(17, pool.slot_at(L, 3)), (200, pool.slot_at(L, C - 1)), (9, staging)]
        at = [staging + (2 + 2 * k) * pooled.run_bytes for k in range(22)]
        batch = list(zip([*range(30, 47), 60, 62, 255], at, strict=False))
        pool.pack(L, places[:1], step=True)
        pool.pack(L, places[1:], few=False, ahead=(L, [e for e, _ in batch[:P._Reads.BATCH]]))
        pool.pack(L, batch, few=False, ahead=(L, [70, 71]))
        misses = list(zip((100, 99), at[-2:], strict=True))  # (not the experts read ahead)
        pool.pack(L, misses, step=True)
        places += batch + misses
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


def test_read_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    """``read_modes`` (auto): the file's mapping where the free memory holds 1.2 times the file's experts; direct reads
    for a prompt's experts where it does not, a decode step's misses through the cache while it holds 1.2 times those
    that no slot holds, direct ones below; on Windows through the cache whatever the memory; ``ARTLITE_DIRECT_IO`` 1 and 0
    set both on either system."""
    path = qwen4_gguf()
    require(path)
    g = GGUFFile(path)
    cfg = QwenConfig.from_gguf(g)
    pooled, E, C = QwenImage(g, cfg, mtp=False, pool=128), cfg.n_experts, 128
    experts = sum(g.tensor_info[t][3] for t in {t for r in pooled.slabs for b in r.blocks for t in b.tensors})
    whole, rest = experts / P.DIRECT_ROOM, experts * (E - C) / E / P.DIRECT_ROOM  # (the bounds: a byte each side)
    for windows in (False, True):
        monkeypatch.setattr(P.portable, "WINDOWS", windows)
        monkeypatch.delenv("ARTLITE_DIRECT_IO", raising=False)
        for free, want in ((whole + 1, (P.MAPPED, P.MAPPED)), (whole - 1, (P.DIRECT, P.CACHED)),
                           (rest + 1, (P.DIRECT, P.CACHED)), (rest - 1, (P.DIRECT, P.DIRECT))):
            monkeypatch.setattr(P.portable, "available_memory", lambda free=int(free): free)
            assert P.read_modes(pooled, g) == ((P.CACHED, P.CACHED) if windows else want), (free, experts)
        for mode, want in (("1", (P.DIRECT, P.DIRECT)), ("0", (P.MAPPED, P.MAPPED))):
            monkeypatch.setenv("ARTLITE_DIRECT_IO", mode)
            assert P.read_modes(pooled, g) == want

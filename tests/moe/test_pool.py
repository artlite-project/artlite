"""The expert pool's host side (``artlite.moe.pool``), without the NPU: the LRU of the decode's misses
(``ExpertPool.serve``), a prefill chunk's experts through the ring and the slots after it (``chunk``, ``route``,
``finish``), the cuts' reading and rewriting of the routing's control packets (``Cuts``: the packets
``route.packet_words`` builds, as the helper core writes them) and, with Qwen4's file, an expert packed into a slot and
into the ring byte for byte the resident image's run."""

import threading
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
    """A pool of a stand-in image (``layers`` of E experts, C slots each, the ring of two layers' E - C runs after them)
    whose packs and copies are recorded, not made."""

    def __init__(self, *, C: int, E: int, layers: tuple[int, ...] = (0, 3)):
        slabs = [SimpleNamespace(layer=L, cols=2 * E, offset=i * 2 * C * STRIDE, col_stride=STRIDE,
                                 blocks=[SimpleNamespace(tensors=(f"blk.{L}.ffn_gate_up_exps.weight",))])
                 for i, L in enumerate(layers)]
        regions = {("exp_gu", L): SimpleNamespace(n_rt=3, n_kc=1) for L in layers} \
            | {("exp_down", L): SimpleNamespace(n_rt=2, n_kc=1) for L in layers}
        image = SimpleNamespace(pool=C, slabs=slabs, staging=2 * (E - C), staging_at=len(layers) * 2 * C * STRIDE,
                                run_bytes=2 * STRIDE, _index={}, region=lambda L, name: regions[(name, L)])
        super().__init__(image, GGUFFile.__new__(GGUFFile), np.zeros(0, np.uint8), BASE, direct=False)
        self.done: list[tuple[int, list[tuple[int, int]]]] = []
        self.copied: list[list[tuple[int, int, int]]] = []

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True,
             ahead: tuple[int, list[int]] | None = None, step: bool = False) -> float:
        if experts:  # (as ``ExpertPool.pack``: nothing to pack, nothing done)
            self.done.append((L, list(experts)))
        return 0.0

    def _copy(self, runs: list[tuple[int, int, int]]) -> float:
        self.copied.append(list(runs))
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


def test_ring() -> None:
    """A chunk's visits pack every expert the slots do not hold into the ring's half of the visit (in id order; a layer
    never filled: its empty slots take the lowest ids first), two visits ahead of the routing; once a visit's experts
    have run, its slots take its C most used (ties: the resident ones first, then the lower id), copied from the ring
    into the slots of no wanted expert (empty ones first, then the least recently used), and their clocks follow the
    counts, so that the decode's first miss replaces the least used."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1; layer 3 empty)
    pool.done.clear()
    run = {L: [pool.slot_at(L, s) for s in range(C)] for L in (0, 3)}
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
    assert [pool.slot[3][e] for e in (5, 6)] == [0, 1] and pool.slot[3][2] == 2
    pool.done.clear()
    pool.chunk([0, 3], 4096)  # (the next chunk's ring: what the slots now leave out)
    pool.settle()
    assert pool.done[0] == (0, list(zip([e for e in range(E) if e not in (1, 2, 7, 3)], ring[0])))
    pool.route(0, counts)
    pool.route(3, c3)
    pool.finish()
    pool.done.clear()
    assert list(pool.serve(0, np.array([11]))) == [1]  # (expert 2's slot: the least used of the chunk's four)
    assert pool.done == [(0, [(11, run[0][1])])]


def test_ring_routed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A visit's packs ahead run in batches: a job that starts once the visit's routing is known takes all that are
    left, only the experts it uses besides the empty slots' fills; one that starts before packs its batch."""
    monkeypatch.setattr(P, "STAGE_BATCH", 4)
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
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
    assert sorted(pool.expert[0]) == [4, 5, 6, 9] and len(pool.done) == 2
    with pytest.raises(AssertionError):  # (a visit's routings: each chunk of the group, the layers in order)
        pool.route(0, a)


def test_ring_short() -> None:
    """A short chunk packs each visit's experts at its routing, only those it uses: the empty slots take them first,
    the others go to the ring; its slots settle as a long chunk's."""
    E, C = 16, 4
    pool = Recorded(C=C, E=E)
    pool.serve(0, np.array([1, 2]))  # (layer 0: 1 in slot 0, 2 in slot 1, slots 2 and 3 empty; layer 3 empty)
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
    assert pool.done[1] == (3, [(5, pool.slot_at(3, 0)), (6, pool.slot_at(3, 1))])
    pool.finish()
    pool.settle()
    assert pool.copied == [[(pool.slot_at(0, 1), ring[rest0.index(15)], 2 * STRIDE)]]
    assert [pool.slot[0][e] for e in (1, 15, 5, 9)] == [0, 1, 2, 3] and pool.expert[3][2] == -1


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


@pytest.mark.parametrize("reads", ["mapped", "direct", "steps"])
def test_place(reads: str) -> None:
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
    pool = P.ExpertPool(pooled, g, out, 0, direct=reads != "mapped")
    assert (pool.reads is not None) == (reads != "mapped")
    if reads == "steps":
        pool.reads.steps = _native.FileReads([p for p, _ in g.files], False, P.READ_THREADS)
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
        batch = [(e, staging + (2 + 2 * k) * pooled.run_bytes) for k, e in enumerate([*range(30, 47), 60, 62, 255])]
        pool.pack(L, places[:1], step=True)
        pool.pack(L, places[1:], few=False, ahead=(L, [e for e, _ in batch[:P._Reads.BATCH]]))
        pool.pack(L, batch, few=False)
        places += batch
        for e, at in places:
            assert np.array_equal(out[at:at + n], resident[e * n:(e + 1) * n]), (L, e)
            assert out[at:at + n].any()
            assert not out[at - 64:at].any() and not out[at + n:at + n + 64].any()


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


@pytest.mark.parametrize("slots", [4, 8])
def test_cuts_les(slots: int) -> None:
    """LES's cuts: the routing cut serves the layer's experts and splits the routing's items into the resident and the
    missing pass (each pass's metadata: its items in the routing's order, M_NT / M_NTH, M_LES 1 and 2; the resident
    pass's packets in the routing's objects, the missing pass's in the layer's LES region; every BD's address the
    expert's slot's run); the pack cut packs the misses into their slots. A pass of no items is its sentinel."""
    from artlite.decode import protocol as M
    from artlite.moe import steps

    E, C = 64, 24
    pool = Recorded(C=C, E=E, layers=(0, 3))
    pitch = steps.cp_bytes(slots) + 4352  # (a column's routing objects and expert object: the overlay's pitch)
    base_at = 4096
    cp = {L: base_at + i * (COLS * pitch + COLS * 4352 + 1024) for i, L in enumerate(pool.layers)}
    les = {L: cp[L] + COLS * pitch for L in pool.layers}
    size = cp[3] + COLS * pitch + COLS * 4352 + 1024
    act = np.zeros(size, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les, a_chain=4 if slots == 8 else 1, a_packet=3)
    words = act.view(np.uint32)
    U = [40, 3, 17, 60, 8, 21, 33, 50, 12]
    items = [[(U[c], 0, 1)] for c in range(COLS)]
    items[0].append((U[-1], 0, 0))
    items[1].append((U[-1], 1, 1))
    if slots == 8:
        items[2] += [(e, 0, 1) for e in (1, 2, 4, 5, 6)]
    used = sorted({e for c in items for e, _, _ in c})
    pbm, mw = steps.MR.rbuf_meta(slots), steps.MR.les_meta_words(slots)
    ia, iw, ta = steps.MR.item_at(slots), steps.MR.item_words(slots), steps.MR.tpl_at(slots)

    mw = steps.MR.les_meta_words(slots)

    def em_of(c: int, L: int) -> np.ndarray:
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, len(items[c])  # (F_MAIN | F_EXPERT, M_NS, M_NITEM)
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2  # (per = 5 A objects an item's half)
        for i, (e, h0, h1) in enumerate(items[c]):
            m[ia + iw * i] = e | h0 << 8 | h1 << 9
            for s in range(min(4, slots)):
                m[ia + iw * i + 1 + s] = np.float32(0.5).view(np.int32)
        m[M.M_NT] = sum((h1 - h0 + 1) * 5 for _, h0, h1 in items[c])
        m[M.M_NTH] = 0
        return m

    # (the place of the expert object's metadata in a column's routing objects: cp + XB + 4 * rbuf_meta)
    def em_at(L: int, c: int) -> int:
        return (cut_at(L, c) + 4 * pbm) // 4

    def cut_at(L: int, c: int) -> int:
        return cp[L] + c * pitch

    # (the routing's metadata, written where the NPU's drain put it; the LES region's templates: the host's)
    for L in pool.layers:
        for c in range(COLS):
            a = (cut_at(L, c) + 4 * pbm) // 4
            words[a:a + mw] = em_of(c, L)
            la = (les[L] + c * 4352) // 4
            words[la:la + mw] = 0
            words[la + ta:la + ta + 2 * steps.META] = 7  # (the host's template words: kept)
    L = 3
    base = BASE + pool.first[L].offset
    items_all = [a for a in items]
    # (the pool before the cut: the first used[-2] experts resident (their slots, id order), the last two missing)
    slot = {e: s for s, e in enumerate(used)}
    resident = set(used[:-2])
    for e in resident:
        pool.slot[L][e] = slot[e]
        pool.expert[L][slot[e]] = e
        pool.last[L][slot[e]] = 1
    pool.clock = 1
    cuts.begin()  # (the probe words zeroed, as before a step)
    for c in range(COLS):
        pk = MR.packet_words(items_all[c], base=base, stride=STRIDE, a_packet=3, slots=slots)
        at = cut_at(L, c) // 4
        words[at:at + pk.size] = pk
    cuts.cut(2)  # (cut 2 k = the routing cut of layer k, cut 2 k + 1 its pack cut: layers [0, 3])
    assert cuts._les_events == [("routing", L)]
    assert pool.done == [] and pool.misses == len(used) - len(resident) and pool.uses == len(used)
    assert all(pool.slot[L][e] == slot[e] for e in used)
    per = 5
    for c in range(COLS):
        a = em_at(L, c)
        res = words[a:a + mw].astype(np.int32)
        la = (les[L] + c * 4352) // 4
        mis = words[la:la + mw].astype(np.int32)
        ritems = [it for it in items_all[c] if it[0] in resident]
        mitems = [it for it in items_all[c] if it[0] not in resident]
        assert res[M.M_LES] == 1 and mis[M.M_LES] == (2 if ritems else 0), c
        assert res[M.M_NITEM] == len(ritems) and mis[M.M_NITEM] == len(mitems), c
        assert res[M.M_NT] == sum((h1 - h0 + 1) * per for _, h0, h1 in ritems)
        assert mis[M.M_NT] == sum((h1 - h0 + 1) * per for _, h0, h1 in mitems)
        assert words[la + ta:la + ta + 2 * steps.META].view(np.int32).tolist() == [7] * (2 * steps.META)
        for k, (e, h0, h1) in enumerate(ritems):
            assert res[ia + iw * k] == e | h0 << 8 | h1 << 9
            assert res[ia + iw * k + 1:ia + iw * k + 1 + min(4, slots)].view(np.float32).tolist() == [0.5] * min(4, slots)
        for k, (e, h0, h1) in enumerate(mitems):
            assert mis[ia + iw * k] & 255 == e
        # (the packets: the resident pass's in the routing region, the missing pass's in the LES region)
        want_r = MR.packet_words([(slot[e], h0, h1) for e, h0, h1 in ritems], base=base, stride=STRIDE, a_packet=3,
                                 slots=slots) if ritems else MR.les_empty(slots)
        want_m = MR.packet_words([(slot[e], h0, h1) for e, h0, h1 in mitems], base=base, stride=STRIDE, a_packet=3,
                                 slots=slots) if mitems else MR.les_empty(slots)
        pk = (cut_at(L, c)) // 4
        assert np.array_equal(words[pk:pk + want_r.size], want_r), c
        pklen = steps.MR.les_pk_len(slots)
        assert np.array_equal(words[la + steps.MR.les_pk_word(slots):la + steps.MR.les_pk_word(slots) + pklen],
                              want_m[:pklen]), c
    assert pool.done == []
    cuts.cut(3)  # (the pack cut of layer 3: the misses packed into their slots)
    assert cuts._les_events[-1] == ("pack", L)
    assert pool.done == [(L, [(e, pool.slot_at(L, slot[e])) for e in used if e not in resident])]  # (the misses in id order)


def test_cuts_les_all_resident() -> None:
    """LES's routing cut with every expert resident and one with none: the passes' sentinels."""
    E, C = 16, 16
    pool = Recorded(C=C, E=E, layers=(0,))
    slots = 4
    from artlite.decode import protocol as M
    from artlite.moe import steps

    pitch = steps.cp_bytes(slots) + 4352
    cp = {0: 4096}
    les = {0: cp[0] + COLS * pitch}
    act = np.zeros(les[0] + COLS * 4352 + 1024, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les)
    # (every expert resident: prewarm the slots with the experts the routing uses)
    ids = list(range(8))
    pool.slot[0][:] = -1
    pool.expert[0][:] = -1
    pool.slot[0][ids] = np.arange(len(ids))
    pool.expert[0][np.arange(len(ids))] = ids
    words = act.view(np.uint32)
    pbm, ia = steps.MR.rbuf_meta(slots), steps.MR.item_at(slots)
    mw = steps.MR.les_meta_words(slots)
    items = [[(ids[c], 0, 1)] for c in range(COLS)]
    cuts.begin()
    for c in range(COLS):
        a = (cp[0] + c * pitch + 4 * pbm) // 4
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, 1
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2
        m[ia] = ids[c] | 1 << 9
        m[M.M_NT] = 2 * 5
        words[a:a + mw] = m
        pk = MR.packet_words(items[c], base=BASE, stride=STRIDE, a_packet=3, slots=slots)
        words[(cp[0] + c * pitch) // 4:(cp[0] + c * pitch) // 4 + pk.size] = pk
    cuts.cut(0)  # (the routing cut: every item resident)
    la = (les[0] + 0) // 4
    assert words[la + M.M_LES] == 2 and words[la + M.M_NITEM] == 0
    assert np.array_equal(words[la + steps.MR.les_pk_word(slots):la + steps.MR.les_pk_word(slots) + steps.MR.les_pk_len(slots)],
                          MR.les_empty(slots))
    a = (cp[0] + 0 * pitch + 4 * pbm) // 4
    assert words[a + M.M_LES] == 1 and words[a + M.M_NITEM] == 1
    assert sorted(pool.done) == [] and pool.misses == 0
    cuts.cut(1)
    assert pool.done == []


def test_cuts_les_async_pack_waits() -> None:
    """LES async: the routing cut submits the misses' pack (the shared buffer copied: the next cut's serve overwrites
    it), the pack cut waits for it (the missing pass is dispatched after: the run's output is then deterministic). A
    fake executor runs the job only at the future's ``result()``: nothing is packed at the routing cut, everything at
    the pack cut."""
    E, C = 16, 16
    pool = Recorded(C=C, E=E, layers=(0,))
    slots = 4
    from artlite.decode import protocol as M
    from artlite.moe import steps

    pitch = steps.cp_bytes(slots) + 4352
    cp = {0: 4096}
    les = {0: cp[0] + COLS * pitch}
    act = np.zeros(les[0] + COLS * 4352 + 1024, np.uint8)
    dev = SimpleNamespace(act=act)
    dev.view = lambda name: act
    dev.flush_lines = lambda name, offs: None
    dev.fetch = lambda name, *a: None
    cuts = P.Cuts(pool, dev, cp, pitch, slots, les=les)
    cuts._les_async = True  # (the sidecar path's: forced here; the fake executor below is the worker)

    from collections.abc import Callable

    class Fut:
        def __init__(self, fn: Callable[[], object]) -> None:
            self.fn, self.ran, self.val = fn, False, None

        def result(self):
            if not self.ran:
                self.val = self.fn()
                self.ran = True
            return self.val

    class Deferred:
        """An executor whose job runs in ``result()`` (never at ``submit``)."""

        def __init__(self) -> None:
            self.jobs = []

        def submit(self, fn: Callable[[], object]) -> Fut:
            fut = Fut(fn)
            self.jobs.append(fut)
            return fut

    cuts._pack_exec = Deferred()
    words = act.view(np.uint32)
    pbm, ia = steps.MR.rbuf_meta(slots), steps.MR.item_at(slots)
    mw = steps.MR.les_meta_words(slots)
    items = [[(0, 0, 1)] for _ in range(COLS)]  # (expert 0: the miss; serve puts it into a slot)
    cuts.begin()
    for c in range(COLS):
        a = (cp[0] + c * pitch + 4 * pbm) // 4
        m = np.zeros(mw, np.int32)
        m[0], m[1], m[24] = 1 << 5 | 1 << 21, C, 1
        m[M.M_RTGU], m[M.M_RTDN] = 3, 2
        m[ia] = 0 | 1 << 9
        m[M.M_NT] = 2 * 5
        words[a:a + mw] = m
        pk = MR.packet_words(items[c], base=BASE, stride=STRIDE, a_packet=3, slots=slots)
        words[(cp[0] + c * pitch) // 4:(cp[0] + c * pitch) // 4 + pk.size] = pk
    cuts.cut(0)  # (the routing cut: the miss submitted, not packed)
    assert pool.done == [] and len(cuts._pack_exec.jobs) == 1 and cuts._pack_fut is not None
    assert cuts.les_m[0] == 1
    pool.missed[:] = -1  # (the next likely cut's serve would overwrite the shared buffer; ours was copied)
    cuts.cut(1)  # (the pack cut: the job run and waited for before returning)
    assert cuts._pack_fut is None and cuts._pack_exec.jobs[0].ran
    slot = int(pool.slot[0][0])
    assert pool.done == [(0, [(0, pool.slot_at(0, slot))])]
    assert pool.misses == 1 and pool.uses == 1

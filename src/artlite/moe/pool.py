"""An exact expert pool: an MoE model whose weight image holds C of each layer's E experts (``decode.image``'s ``pool``)
and packs the others from the model file when a token routes to them. Every routed expert runs, from its slot, so the
outputs are the resident image's bit for bit; the image takes C / E of the experts' memory (Qwen4-35B-A3B UD-IQ4_XS at
128 of 256 slots: 11.24 GB instead of 20.13).

The decode (``Cuts``): a step's transaction is cut after each MoE layer's routing (``moe.steps``: the part ends once the
routing's objects are in DDR, with nothing in flight; the next one pushes the shared expert's down, then the routing's
control packets). While the part ends, the host reads the layer's control packets in DDR (each column's: ``probes``, a
header word of each of their 64-byte lines, zeroed before the step, all nonzero once the drain wrote them), takes the
experts from their addresses (the helper core computes expert e's half h at the layer's slab base + (2 e + h) stride
as if every expert were resident), makes them resident (``ExpertPool.serve``: a per-layer LRU over the slots, a missing
expert packed from the file into the least recently used slot that the step does not use), rewrites the addresses to
their slots, and queues the next part (``_native.moe_pool_cut``: ~2 us without a miss). The NPU waits for it: a layer
whose experts are all resident costs ~80 us on Strix Halo, a miss its pack besides (~0.21 ms from the page cache).

The prefill (``moe.prefill``): per chunk and MoE layer, while the shared expert's piece runs, the slots become the C
experts the chunk uses most (``ExpertPool.stage``; on ties the resident ones), packed into the slots of the experts they
replace, and the chunk's other experts go to the staging area (one layer's at a time: the layers' blocks run one after
another); after a prompt the slots hold its last chunk's most used experts. Each expert the chunk uses but no slot held
is packed once.

A pack reads the tensors' rows through the file's mapping (from the page cache, else the disk) and gives the layer's
tensors' pages back after (``GGUFFile.release``: whole tensors, as a page fault maps the pages around the expert's too):
the process's RSS does not grow with the experts it read. From the page cache an expert packs in ~0.12 ms in a chunk's
batch and ~0.21 ms alone in a decode step, from the disk in ~1.4 ms (scattered reads of 0.6 MB, ~1.3 GB/s on Strix
Halo's SSD)."""

import os
import time
from typing import Any

import numpy as np

from .. import _native
from ..decode.image import _pack_tiles
from ..gguf_model import GGUFFile
from ..operators.design import COLS
from . import route as MR

# a miss's pack: one expert's tiles (1.78 MB of UD-IQ4_XS) in items of 64 rows on up to 12 threads, one a core
# (Strix Halo: ~0.17 ms from the page cache; 8 threads of 128 rows ~0.22)
PACK_THREADS, PACK_ROWS = max(1, min(12, (os.cpu_count() or 2) // 2)), 64
POLL_S = 2.0  # (a cut's wait for its packets at most: the driver's hang detection)


class ExpertPool:
    """The slots of a pooled image (``image.pool`` C per MoE layer) in its buffer ``out`` (uint8; ``base``: its device
    address): which expert each slot holds, an LRU clock per slot, the packs."""

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int, *, threads: int = 0):
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.C, self.E = image.pool, image.slabs[0].cols // 2
        self.layers = list(dict.fromkeys(r.layer for r in image.slabs))
        self.first = {L: next(r for r in image.slabs if r.layer == L) for L in self.layers}  # (a layer's slab base)
        self.expert = {L: np.full(self.C, -1, np.int64) for L in self.layers}  # (each slot's expert, -1: empty)
        self.slot = {L: np.full(self.E, -1, np.int64) for L in self.layers}  # (each expert's slot, -1: not resident)
        self.last = {L: np.zeros(self.C, np.int64) for L in self.layers}  # (each slot's last use: ``clock``)
        self.clock = 0
        self.missed = np.empty((self.C, 2), np.int64)  # (a step's misses: expert, slot)
        self.threads = threads or PACK_THREADS
        self._blocks: dict[int, list] = {}
        self._mapped: set[int] = set()  # (layers whose packs left the file's pages mapped: ``release``)
        self._tensors = {L: sorted({t for r in image.slabs if r.layer == L for b in r.blocks for t in b.tensors})
                         for L in self.layers}
        # (the decode's expert uses, those missed, its packs' seconds; the prefill's experts packed into slots, into
        # the staging area, its packs' seconds)
        self.uses = self.misses = self.staged = self.slotted = 0
        self.decode_s = self.prefill_s = 0.0

    def slot_at(self, L: int, s: int) -> int:
        """Slot s's run in the image (byte offset)."""
        r = self.first[L]
        return r.offset + 2 * s * r.col_stride

    def stride(self, L: int) -> int:
        """A half's bytes of layer L's experts (the slab regions' column stride)."""
        return self.first[L].col_stride

    # ------------------------------------------------------------------
    # Packing
    # ------------------------------------------------------------------

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True) -> float:
        """Pack layer L's experts (e, at) into the runs at byte ``at`` of the image (``few``: in ``threads`` threads and
        items of ``PACK_ROWS``, else one thread a core), then give the file's pages they were read from back (module
        docstring; ``release`` False: at the next ``release``). Returns its seconds."""
        if not experts:
            return 0.0
        t0 = time.perf_counter()
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        kw = {"threads": self.threads, "item_rows": PACK_ROWS} if few else {}
        _pack_tiles(self.out, self.img.place(self._blocks[L], experts), **kw)
        self._mapped.add(L)
        if release:
            self.release()
        return time.perf_counter() - t0

    def release(self) -> None:
        """Give the file's pages that packs read back (whole tensors: the page faults map the pages around an
        expert's too)."""
        for L in self._mapped:
            for name in self._tensors[L]:
                self.gguf.release(name)
        self._mapped.clear()

    # ------------------------------------------------------------------
    # The decode: experts made resident for a step
    # ------------------------------------------------------------------

    def serve(self, L: int, experts: np.ndarray) -> np.ndarray:
        """The slots of layer L's ``experts`` (distinct ids) for a step (``_native.moe_pool_serve``: the resident ones',
        the others packed into the least recently used slots that hold none of them; ``Cuts``' native cut serves its
        experts so). Their slots' clocks advance."""
        self.clock += 1
        m = _native.moe_pool_serve(np.ascontiguousarray(experts, np.int64), self.slot[L], self.expert[L], self.last[L],
                                   self.clock, self.missed)
        self.served(L, len(experts), m)
        return self.slot[L][experts]

    def served(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L served, m of them missed (``missed``' first m (expert, slot) pairs): their
        packs in ``threads`` threads, the file's pages given back at the next ``release`` (``Cuts``': while the NPU
        runs)."""
        self.uses += n
        if m:
            self.misses += m
            self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in self.missed[:m]],
                                       release=False)

    # ------------------------------------------------------------------
    # The prefill: a chunk's experts
    # ------------------------------------------------------------------

    def stage(self, L: int, counts: np.ndarray) -> np.ndarray:
        """Layer L's experts for a prefill chunk that uses expert e counts[e] times: the slots take the C most used
        (ties: resident first, then the lower id), packed into the slots of the experts they replace (empty ones first,
        then the least recently used); the other used ones are packed into the staging area. Returns each expert's run
        (byte offset in the image; -1: unused). The slots' clocks follow the counts (the most used, the most recent)."""
        slot, expert, last = self.slot[L], self.expert[L], self.last[L]
        used = np.flatnonzero(counts > 0)
        order = np.array(sorted(used.tolist(), key=lambda e: (-int(counts[e]), bool(slot[e] < 0), e)), np.int64)
        want, rest = order[:self.C], order[self.C:]
        new = want[slot[want] < 0]
        cand = np.flatnonzero(~np.isin(expert, want))  # (slots of no wanted expert: empty, then least recent)
        free = cand[np.argsort(np.where(expert[cand] >= 0, last[cand], -1), kind="stable")][:len(new)]
        old = expert[free]
        slot[old[old >= 0]] = -1
        expert[free], slot[new] = new, free
        assert len(rest) <= self.img.staging, (len(rest), self.img.staging)
        at = np.full(self.E, -1, np.int64)
        at[want] = [self.slot_at(L, int(s)) for s in slot[want]]
        at[rest] = self.img.staging_at + np.arange(len(rest)) * self.img.run_bytes
        packs = [(int(e), int(at[e])) for e in (*new, *rest)]
        self.prefill_s += self.pack(L, packs, few=len(packs) <= 2)
        self.slotted += len(new)
        self.staged += len(rest)
        last[slot[want[::-1]]] = self.clock + 1 + np.arange(len(want))  # (the least used first)
        self.clock += 1 + len(want)
        return at

    def stats(self) -> str:
        """The counters, for a report: the decode's hits and packs, the prefill's packs."""
        hit = 1 - self.misses / max(self.uses, 1)
        return (f"experts in {self.C} slots of {self.E}: decode {hit:.1%} of {self.uses} uses resident, "
                f"{self.misses} packed in {self.decode_s:.2f} s; prefill {self.slotted} packed into slots and "
                f"{self.staged} staged in {self.prefill_s:.2f} s")


class Cuts:
    """The decode step's host side at its cuts (``overlay.OverlayDevice.cuts``): before the step the probe words of
    every MoE layer's control packets zeroed (``begin``), at cut k layer ``layers[k]``'s packets read, its experts made
    resident and the packets' addresses rewritten (``cut``: ``_native.moe_pool_cut``, then the misses' packs). ``cp``:
    per layer the ACT buffer's offset of column 0's routing objects (a column's ``pitch`` bytes apart); ``slots``: the
    design's."""

    def __init__(self, pool: ExpertPool, dev: Any, cp: dict[int, int], pitch: int, slots: int):
        self.pool, self.dev = pool, dev
        self.layers = [L for L in cp if L in pool.first]
        self.words = dev.view("ACT").view(np.uint32)
        chains = 2 if slots == 8 else 1
        task = [k * MR.TASK2_AT for k in range(chains)]
        n = task[-1] + MR.PACKET_WORDS
        heads = sorted({b + i for b in task for i in _HEADERS})  # (every write's header words: nonzero)
        probe = sorted({next(h for h in heads if h // 16 == ln) for ln in {h // 16 for h in heads}})
        assert all(cp[L] % 64 == 0 for L in cp) and pitch % 64 == 0 and len(probe) == -(-n // 16), probe
        col = np.arange(COLS, dtype=np.int64) * pitch
        self.at = {L: (cp[L] + col)[:, None] // 4 for L in self.layers}  # (word index of each column's first word)
        self.probe = {L: (self.at[L] + np.array(probe)).ravel() for L in self.layers}
        bd = np.array([b + 12 * i for b in task for i in range(MR.MAX_ITEMS)], np.int64)  # (each BD's first word)
        self.len_w = {L: (self.at[L] + bd + 2).ravel() for L in self.layers}  # (each column's BDs' length words)
        self.zero = np.concatenate([self.probe[L] for L in self.layers])
        self.base = {L: pool.base + pool.first[L].offset for L in self.layers}  # (device address of slot 0)

    def begin(self) -> None:
        """Before a step: every layer's probe words zeroed in DDR."""
        self.words[self.zero] = 0
        self.dev.flush_lines("ACT", self.zero * 4)

    def cut(self, k: int) -> None:
        """At cut k: layer ``layers[k]``'s packets once in DDR (polled), their experts resident, their addresses
        rewritten (and flushed)."""
        L, pool = self.layers[k], self.pool
        pool.release()  # (the last cut's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        try:
            m, n = _native.moe_pool_cut(self.words, self.probe[L], self.len_w[L], self.base[L], pool.stride(L),
                                        pool.slot[L], pool.expert[L], pool.last[L], pool.clock, pool.missed, POLL_S)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        pool.served(L, n, m)


# the header words of a control task's writes (``route.packet_words``: per BD two writes of a stream header and a
# control header, then the push's and the lock's)
_HEADERS = tuple(sorted({12 * i + j for i in range(MR.MAX_ITEMS) for j in (0, 1, 6, 7)} | {60, 61, 63, 64}))
assert max(_HEADERS) < MR.PACKET_WORDS

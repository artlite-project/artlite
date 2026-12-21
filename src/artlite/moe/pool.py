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

The prefill (``moe.prefill``): a chunk's MoE layers are visited in its program's order, and the experts that the slots
do not hold pass through a ring of two layers' runs (the image's staging area). A worker thread packs visit k's E - C
non-resident experts into the ring's half k % 2 ahead (``chunk``: the first two visits, before the program starts;
``route``: visit k + 1, once visit k - 1's experts have run), all of them since a chunk's routing is known only at its
router and a chunk of 4096 tokens uses nearly every expert, in batches of ``STAGE_BATCH``: a batch that starts once the
visit's routing is known packs only the experts the chunk uses. A chunk of fewer than ``AHEAD_TOKENS`` valid tokens,
whose layers take a few ms and which uses few experts that the slots do not hold, packs each visit's at its routing,
only those it uses. The host waits for them only before the experts' GEMMs (``ready``), so that the packs run while
the NPU computes the layers before, or the layer's shared expert. Once a visit's experts have run (at the next visit's
routing, or after the program: ``finish``), its slots take the C experts the chunk used most (on ties the resident
ones), copied from the ring into the slots of the least used (``_settle``): after a prompt the slots hold its last
chunk's most used experts. A pool never filled takes the lowest ids into its empty slots at its first visit (a short
chunk's: the experts it uses). The decode waits for the worker's last job before its first step (``settle``). A
group of chunks that the prefill runs layer-major (``GROUP_CHUNKS``, ``qwen35.prefill``'s "groups") routes each visit
once per chunk (``chunk``'s ``routings``): its experts packed once for all of them, its slots settled to the most used
of their counts' sum.

A drafter's verify step of S tokens routes all of them before its cut, which serves the union of their experts (the
design of 8 slots: two control tasks a column, ``Cuts``). An MTP block (``qwen35.draft``) holds its MoE layer's experts
in a pool of its own with the same C and no staging area (``decode.image``'s ``STAGING``: its prompt's records run no
experts), its draft steps cut after their routing as the model's steps are. Qwen4 35B-A3B UD-IQ4_XS at 128 slots
decodes a 1K prompt's reply 0.89x as fast as the resident image with its MTP block and 0.92x with its DFlash2 drafter.

A pack reads the tensors' rows through the file's mapping (from the page cache, else the disk) and gives the layer's
tensors' pages back after (``GGUFFile.release``: whole tensors, as a page fault maps the pages around the expert's too):
the process's RSS does not grow with the experts it read. From the page cache an expert packs in ~0.12 ms in a chunk's
batch and ~0.21 ms alone in a decode step. Where the file's experts exceed 1.2 times the available memory (llama.cpp's
MoE cache's rule: the page cache could not keep them; ``settings.DIRECT_IO``), the experts are read past the page cache
instead (``_Reads``: ``_native.FileReads``' direct reads of the experts' rows into a staging buffer, the adjacent
experts of a tensor in one read, then packed from there; a decode miss ~1.1 ms on Strix Halo's SSD, the pages faulted
in through the mapping ~1.5 ms; a prefill visit's 128 experts ~70 ms, 3.1 GB/s, through the mapping ~1.3 GB/s). A
decode step's misses are read past it only where the experts that no slot holds exceed it too; else the same reads go
through the page cache, which then keeps the experts the steps miss (``_Reads.steps``). On a machine of 32 GB with a
pool of 16 GB, the misses through the cache make the decode 2% faster over a 584-token reply after a 32K prompt, and
more as the session goes on; a prompt's staging through the cache took 1.35x as long cold, so it stays direct."""

import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _native, portable, settings, txn
from ..decode.image import _pack_tiles
from ..decode.protocol import M_FLAGS, M_LES, M_NITEM, M_NT, M_NTH, XB
from ..gguf_model import GGUFFile
from ..operators.design import COLS
from . import route as MR
from .sidecar import Sidecar, SidecarReader, load_sidecar

# a miss's pack: one expert's tiles (1.78 MB of UD-IQ4_XS) in items of 64 rows on up to 12 threads, one a core
# (Strix Halo: ~0.17 ms from the page cache; 8 threads of 128 rows ~0.22)
PACK_THREADS, PACK_ROWS = max(1, min(12, (os.cpu_count() or 2) // 2)), 64
STAGE_BATCH = 16  # (a prefill visit's packs ahead in batches of 16 experts, 28 MB of UD-IQ4_XS: ~2 ms on Strix Halo)
AHEAD_TOKENS = 320  # (a chunk of fewer valid tokens packs a visit's experts at its routing, only those it uses:
# faster below ~320 tokens on Strix Halo, as a short chunk uses few experts that the slots do not hold)
POLL_S = 2.0  # (a cut's wait for its packets at most: the driver's hang detection)
READ_THREADS = 8  # (direct reads: Strix Halo's SSD reads as fast with 8 threads as with 16 or 32)
GROUP_CHUNKS = 2  # (a prompt's chunks of ``AHEAD_TOKENS`` at least run layer-major in groups of this many: each
# visit's experts packed once per group, ``chunk``'s ``routings``; Qwen4 in 16 GiB, its file read past the file cache: a
# 32K prompt 26.9 s instead of 32.4; groups of 4 another 1-2% faster, their copies of the carried buffers 4 slots, the
# decode 2% slower)
DIRECT_ROOM = 1.2  # (direct reads where the file's experts, or for a step's misses those no slot holds, exceed this many
# times the available memory)


def fit_slots(image: Any, need: int, free: int, least: int, *, others: tuple[Any, ...] = ()) -> int:
    """The most experts per MoE layer of a resident image (``image``) whose image of an expert pool holds them with
    ``need`` more bytes in ``free`` bytes: E where the resident image fits, else C < E (each expert fewer saves its run in
    every layer, less two runs of the ring, ``decode.image``); ``others``: resident images whose pools take the same C
    (an MTP drafter's, ``qwen35.draft``: no ring where ``STAGING`` is False). ValueError where fewer than ``least`` (a
    step's experts, each in a slot of its own) would fit."""
    assert not image.pool and image.slabs, "a resident image of an MoE model"
    E, over = image.slabs[0].cols // 2, image.nbytes + sum(o.nbytes for o in others) + need - free
    if over <= 0:
        return E

    def saved(img: Any) -> int:  # (an expert fewer: its runs, less its ring's two)
        runs = [2 * next(r for r in img.slabs if r.layer == L).col_stride
                for L in dict.fromkeys(r.layer for r in img.slabs)]
        return sum(runs) - (2 * max(runs) if img.STAGING else 0)

    per = sum(saved(img) for img in (image, *others))
    C = E - -(-over // per)
    if C < least:
        lowest = image.nbytes + sum(o.nbytes for o in others) - (E - least) * per + need
        raise ValueError(f"{free / 1e9:.1f} GB of free memory: an expert pool of {least} experts a layer takes "
                         f"{lowest / 1e9:.1f} GB with the session's {need / 1e9:.1f} GB besides its weights")
    return C


def direct_reads(image: Any, gguf: GGUFFile) -> tuple[bool, bool]:
    """Whether a pool (``image``) reads its experts past the page cache: a prompt's, a decode step's misses
    (``settings.DIRECT_IO``; auto: where the file's experts exceed ``DIRECT_ROOM`` times the available memory,
    ``portable.available_memory``, measured once the image is allocated; a step's misses only where those that no slot
    holds exceed it too)."""
    mode = settings.DIRECT_IO.get()
    if mode in ("0", "1"):
        return (mode == "1",) * 2
    if mode != "auto":
        raise ValueError(f"{settings.DIRECT_IO.name}={mode!r}: auto, 0 or 1")
    free = portable.available_memory()
    names = {t for r in image.slabs for b in r.blocks for t in b.tensors}
    experts = sum(gguf.tensor_info[t][3] or 0 for t in names)
    if free is None or experts <= DIRECT_ROOM * free:
        return False, False
    E = image.slabs[0].cols // 2
    return True, experts * (E - image.pool) / E > DIRECT_ROOM * free


@dataclass(slots=True)
class _Visit:
    """A prefill visit's experts: its layer, their runs (``at``), its routing's counts once known (``route``), the
    packs (the first ``fills``: empty slots'), how many of them the worker took (``_stage``), its last job."""

    L: int
    at: np.ndarray
    counts: np.ndarray | None
    packs: list[tuple[int, int]]
    fills: int
    done: int = 0
    job: Future | None = None


class ExpertPool:
    """The slots of a pooled image (``image.pool`` C per MoE layer) in its buffer ``out`` (uint8; ``base``: its device
    address): which expert each slot holds, an LRU clock per slot, the packs."""

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int, *, threads: int = 0,
                 direct: bool | None = None, sidecar: str | Sidecar | None = None, sidecar_direct: bool = False,
                 sidecar_drop: bool = False, sidecar_merge: int = 4, sidecar_verify: bool = True):
        """(``direct``: the experts read past the page cache, ``_Reads``, a decode step's misses too; None:
        ``direct_reads``; ``sidecar``: an offline-packed sidecar's manifest (``models.moe_sidecar``) whose entries serve
        the experts it holds, the rest packed from the GGUF; ``sidecar_direct``: its entries read with O_DIRECT,
        ``sidecar_drop``: buffered entries' pages dropped after the read, ``sidecar_merge``: adjacent buffered entries
        merged into one preadv at most, ``sidecar_verify``: check each entry's CRC32 once)"""
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.sidecar: Sidecar | None = None
        self.sidecar_reader: SidecarReader | None = None
        self.sidecar_direct = bool(sidecar_direct)
        self.sidecar_merge = int(sidecar_merge)
        self._sidecar_pool: ThreadPoolExecutor | None = None
        if sidecar is not None:
            if isinstance(sidecar, Sidecar):  # (a manifest loaded for another image: checked against this one)
                sidecar.check_image(image)
                self.sidecar = sidecar
            else:
                self.sidecar = load_sidecar(sidecar, image=image, gguf=gguf)
            self.sidecar_reader = self.sidecar.reader(direct=sidecar_direct, drop=sidecar_drop, verify=sidecar_verify)
        self.sidecar_s = 0.0
        self.sidecar_hits = self.sidecar_fallback = 0
        self.fallback_s = 0.0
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
        # (the decode's expert uses, those missed, its packs' seconds; the prefill's experts packed into the ring, into
        # slots, the worker's seconds, the host's waits for it)
        self.uses = self.misses = self.staged = self.slotted = 0
        self.decode_s = self.prefill_s = self.wait_s = 0.0
        # (the prefill: the chunk's visits (layers), the next one to route, whether they are packed ahead, the visits
        # packed and not settled; the worker thread, its last job)
        self._visits: list[int] = []
        self._k, self._early = 0, True
        self._routings, self._routed, self._cur = 1, 0, 0  # (a visit's routings, those done; the visit routed last)
        self._sum = np.zeros(0, np.int64)  # (a group's visit: its routings' counts so far)
        self._pending: dict[int, _Visit] = {}
        self._worker: ThreadPoolExecutor | None = None
        self._last: Future | None = None
        prompt, steps = direct_reads(image, gguf) if direct is None else (direct, direct)
        self.reads = _Reads(self, steps=steps) if prompt else None
        if self.reads is not None and not self.reads.files.direct:  # (a file system without direct reads: the mapping)
            self.reads = None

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

    def pack(self, L: int, experts: list[tuple[int, int]], *, few: bool = True, release: bool = True,
             ahead: tuple[int, list[int]] | None = None, step: bool = False) -> float:
        """Pack layer L's experts (e, at) into the runs at byte ``at`` of the image (``few``: in ``threads`` threads and
        items of ``PACK_ROWS``, else one thread a core), then give the file's pages they were read from back (module
        docstring; ``release`` False: at the next ``release``). Read past the page cache (``reads``): ``ahead``, a
        layer's experts packed next, whose reads start while these pack; ``step``, a decode step's misses (``_Reads``'
        ``steps``). Returns its seconds."""
        if not experts:
            return 0.0
        t0 = time.perf_counter()
        rest: list[tuple[int, int]] = experts
        if self.sidecar_reader is not None:
            hit = [(e, at) for e, at in experts if (L, e) in self.sidecar.entries]
            rest = [(e, at) for e, at in experts if (L, e) not in self.sidecar.entries]
            if hit:  # (the sidecar's entries: buffered pread or O_DIRECT into an aligned staging buffer, then a copy)
                t1 = time.perf_counter()
                items = [(self.sidecar.entries[(L, e)], self.out[at:at + self.sidecar.entries[(L, e)].nbytes])
                         for e, at in hit]
                r = self.sidecar_reader
                if (len(items) > 1 and getattr(r, "direct", False) and (r._direct_slot_ok is not False)):
                    # (direct-to-slot: one native FileReads batch straight into the slots, then one sfence; the Python
                    # IO pool only when the batch cannot take the slots, e.g. unaligned runs)
                    batch = getattr(r, "read_batch", None) if settings.MOE_NATIVE_BATCH.get() else None
                    if not (batch is not None and batch(items, self.out)):
                        if self._sidecar_pool is None:
                            self._sidecar_pool = ThreadPoolExecutor(max_workers=max(1, min(8, self.threads)))
                        futs = [self._sidecar_pool.submit(r.read_into_direct, en, dst) for en, dst in items]
                        for f in futs:
                            f.result()
                elif hasattr(r, "read_many"):
                    r.read_many(items, merge=self.sidecar_merge)
                else:
                    for en, dst in items:
                        r.read_into(en, dst)
                self.sidecar_s += time.perf_counter() - t1
            self.sidecar_hits += len(hit)
            self.sidecar_fallback += len(experts) - len(hit)
        if rest:  # (the experts the sidecar does not hold: the original path, from the GGUF mapping)
            t1 = time.perf_counter()
            if L not in self._blocks:
                self._blocks[L] = self.img.expert_blocks(L)
            kw = {"threads": self.threads, "item_rows": PACK_ROWS} if few else {}
            if self.reads is not None:
                self.reads.pack(L, rest, ahead, step=step, **kw)
            else:
                _pack_tiles(self.out, self.img.place(self._blocks[L], rest), **kw)
                self._mapped.add(L)
            self.fallback_s += time.perf_counter() - t1
        if release:
            self.release()
        return time.perf_counter() - t0

    def close(self) -> None:
        """Close the sidecar reader's descriptors (and its Python IO pool, if any)."""
        if self._sidecar_pool is not None:
            self._sidecar_pool.shutdown(wait=False)
            self._sidecar_pool = None
        if self.sidecar_reader is not None:
            self.sidecar_reader.close()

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

    def count(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L served, m of them missed (``missed``' first m (expert, slot) pairs): their
        counters (``served``' without the packs: the LES decode's cut that splits a layer's experts packs its misses
        in the next cut, ``Cuts``.cut)."""
        self.uses += n
        if m:
            self.misses += m

    def served(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L served, m of them missed (``missed``' first m (expert, slot) pairs): their
        packs in ``threads`` threads, the file's pages given back at the next ``release`` (``Cuts``': while the NPU
        runs)."""
        self.count(L, n, m)
        if m:
            self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in self.missed[:m]],
                                       release=False, step=True)

    def demand_pack(self, L: int, misses: np.ndarray) -> None:
        """Pack the (expert, slot) pairs of a LES layer's misses (``Cuts``' cut after the resident pass, while the NPU
        computes the resident experts), the file's pages given back at the next ``release``."""
        if not len(misses):
            return
        self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in misses], release=False)

    # ------------------------------------------------------------------
    # The prefill: a chunk's experts through the ring
    # ------------------------------------------------------------------

    def chunk(self, layers: list[int], tokens: int, *, routings: int = 1) -> None:
        """A prefill chunk's MoE layers, in the order its program visits them (each once), for ``tokens`` valid tokens:
        its first two visits' experts packed ahead, or at a short chunk's routing (module docstring). ``routings``: a
        group of chunks run layer-major (``GROUP_CHUNKS``), each visit routed once per chunk, its experts packed once
        (all those the slots do not hold: their union is known at its last routing), each of ``tokens`` at least."""
        assert len(layers) >= 2 and len(set(layers)) == len(layers), layers  # (visit k + 1 packed ahead of visit k's
        # settling: a layer's next visit at least two visits later)
        if self._visits:  # (a chunk that did not end: its packs and settling waited for, nothing of it kept)
            self.settle()
            self._pending.clear()
        self._visits, self._k, self._early = list(layers), 0, tokens >= AHEAD_TOKENS
        assert routings == 1 or self._early, (routings, tokens)
        self._routings, self._routed = routings, 0
        if self._early:
            for k in range(2):
                self._pack_visit(k)

    def route(self, L: int, counts: np.ndarray) -> np.ndarray:
        """Visit k's routing (layer L's experts used counts[e] times): its experts' runs (byte offsets in the image:
        each expert's slot, or its run in the ring's half k % 2), packed now in a short chunk; visit k - 1's experts have
        run (its piece ended before this visit's router), so its slots settle, and in a long chunk visit k + 1's experts
        are packed ahead into that half. A group's visit (``chunk``'s ``routings``): its first routing does so, the
        counts add up to its last one's."""
        k = self._k
        assert self._visits and self._visits[k] == L, (L, self._visits, k)
        if not self._routed:
            if k not in self._pending:
                self._pack_visit(k, counts)
            if k:
                self._settle(k - 1)
            if self._early and k + 1 < len(self._visits) and k + 1 not in self._pending:
                self._pack_visit(k + 1)
        v = self._pending[k]
        self._routed += 1
        if self._routings == 1:
            v.counts = counts
        else:
            self._sum = counts.copy() if self._routed == 1 else self._sum + counts
            if self._routed == self._routings:
                v.counts = self._sum
        if self._routed == self._routings:
            self._k, self._routed = k + 1, 0
        self._cur = k
        return v.at

    def ready(self) -> None:
        """Before the experts' GEMMs of the visit routed last: its packs done (the host waits for them)."""
        t0 = time.perf_counter()
        self._pending[self._cur].job.result()
        self.wait_s += time.perf_counter() - t0

    def finish(self) -> None:
        """After a chunk's program: its last visit's slots settle (the worker's job: ``settle`` waits for it)."""
        assert self._k == len(self._visits), (self._k, self._visits)
        self._settle(self._k - 1)
        self._visits = []

    def settle(self) -> None:
        """Wait for the worker's jobs (before the decode's first step)."""
        if self._last is not None:
            self._last.result()
            self._last = None

    def _pack_visit(self, k: int, counts: np.ndarray | None = None) -> None:
        """Visit k's experts that the slots do not hold (in id order; a layer never filled: its empty slots take the
        lowest ids first) packed into the ring's half k % 2 by the worker (``counts``: the visit's routing known, only
        the experts it uses, into the empty slots first), in batches of ``STAGE_BATCH`` while its routing is not known
        (``_stage``)."""
        L = self._visits[k]
        slot, expert = self.slot[L], self.expert[L]
        empty, fill = np.flatnonzero(expert < 0), np.flatnonzero(slot < 0)
        if counts is not None:  # (the routing known: only experts it uses fill the empty slots)
            fill = fill[counts[fill] > 0]
        fill = fill[:len(empty)]
        empty = empty[:len(fill)]
        expert[empty], slot[fill] = fill, empty
        rest = np.flatnonzero(slot < 0)
        at = np.empty(self.E, np.int64)
        held = np.flatnonzero(slot >= 0)
        at[held] = self.slot_at(L, 0) + 2 * slot[held] * self.stride(L)
        at[rest] = self.img.staging_at + ((k % 2) * (self.E - self.C) + np.arange(len(rest))) * self.img.run_bytes
        v = self._pending[k] = _Visit(L=L, at=at, counts=counts, packs=[(int(e), int(at[e])) for e in (*fill, *rest)],
                                    fills=len(fill))
        self.slotted += len(fill)
        jobs = 1 if counts is not None else -(-len(v.packs) // STAGE_BATCH)
        for _ in range(jobs):
            v.job = self._submit(self._stage, v)

    def _stage(self, v: _Visit) -> float:
        """The worker's job of a visit's packs: the next ``STAGE_BATCH``, or once the visit's routing is known, all
        that are left, only the experts it uses (and the empty slots' fills), the file's pages given back after each
        (a visit's at once: 0.2-0.4 GB more RSS)."""
        t0 = time.perf_counter()
        counts = v.counts  # (``route`` sets it: read once)
        i0 = v.done
        v.done = i1 = len(v.packs) if counts is not None else min(len(v.packs), i0 + STAGE_BATCH)
        rest = [p for p in v.packs[max(i0, v.fills):i1] if counts is None or counts[p[0]]]
        self.staged += len(rest)
        nxt = v.packs[i1:i1 + STAGE_BATCH] if counts is None else []  # (direct reads: the next batch's ahead)
        self.pack(v.L, v.packs[i0:min(i1, v.fills)] + rest, few=False,
                  ahead=(v.L, [e for e, _ in nxt]) if nxt else None)
        return time.perf_counter() - t0

    def _settle(self, k: int) -> None:
        """Visit k's experts have run: layer L's slots take its C most used (ties: resident first, then the lower id),
        each new one copied by the worker from its run in the ring into the slot of no wanted expert (empty ones first,
        then the least recently used); the slots' clocks follow the counts (the most used, the most recent)."""
        v = self._pending.pop(k)
        L, at, counts = v.L, v.at, v.counts
        slot, expert, last = self.slot[L], self.expert[L], self.last[L]
        used = np.flatnonzero(counts > 0)
        want = used[np.lexsort((slot[used] < 0, -counts[used]))][:self.C]  # (stable: equal keys keep the id order)
        new = want[slot[want] < 0]
        cand = np.flatnonzero(~np.isin(expert, want))  # (slots of no wanted expert: empty, then least recent)
        free = cand[np.argsort(np.where(expert[cand] >= 0, last[cand], -1), kind="stable")][:len(new)]
        old = expert[free]
        slot[old[old >= 0]] = -1
        expert[free], slot[new] = new, free
        last[slot[want[::-1]]] = self.clock + 1 + np.arange(len(want))  # (the least used first)
        self.clock += 1 + len(want)
        self.slotted += len(new)
        if len(new):
            n = 2 * self.stride(L)
            self._submit(self._copy, [(self.slot_at(L, int(s)), int(at[e]), n) for e, s in zip(new, free)])

    def _copy(self, runs: list[tuple[int, int, int]]) -> float:
        """Copy runs (to, from, bytes) of the image straight into DRAM; returns its seconds."""
        t0 = time.perf_counter()
        _native.stream_copy(self.out, [(to, self.out[at:at + n]) for to, at, n in runs])
        return time.perf_counter() - t0

    def _submit(self, fn: Any, *args: Any, **kw: Any) -> Future:
        """A job of the worker (one thread: the jobs run in order; started on the process's CPUs, as the first job may
        come from a hook on the CPU of the NPU's interrupts); its seconds into ``prefill_s``."""
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="expert-pool", initializer=portable.start_cpus)

        def job() -> None:
            self.prefill_s += fn(*args, **kw)

        self._last = self._worker.submit(job)
        return self._last

    def stats(self, *, prefill: bool = True) -> str:
        """The counters, for a report: how the experts are read, the decode's hits and packs, the prefill's packs and
        copies (the worker's seconds) and its waits for them (``prefill`` False: a pool of no prefill's, a drafter's)."""
        hit = 1 - self.misses / max(self.uses, 1)
        how = "" if self.reads is None else " (direct reads)" if self.reads.steps.direct else \
            " (direct reads, a step's misses through the file cache)"
        out = (f"experts in {self.C} slots of {self.E}{how}: decode {hit:.1%} of {self.uses} uses resident, "
               f"{self.misses} packed in {self.decode_s:.2f} s")
        out += (f"; prefill {self.staged} staged and {self.slotted} into slots in {self.prefill_s:.2f} s, waited "
                f"for {self.wait_s:.2f} s" if prefill else "")
        if self.sidecar_reader is not None:
            r = self.sidecar_reader
            if self.sidecar is not None and getattr(self.sidecar, "warnings", None):
                out += f"; sidecar provenance warnings: {len(self.sidecar.warnings)} (model file moved/copied?)"
            out += (f"; sidecar {self.sidecar_hits} of {self.sidecar_hits + self.sidecar_fallback} packs: "
                    f"{r.bytes / 1e6:.1f} MB in {self.sidecar_s:.2f} s "
                    f"({r.bytes / 1e6 / max(self.sidecar_s, 1e-9):.0f} MB/s), fallback {self.sidecar_fallback} "
                    f"packs in {self.fallback_s:.2f} s, {r.crc_checked} CRC checked"
                    + ("" if r.verify else " (CRC off)"))
            if getattr(r, "merged_runs", 0):
                out += f", {r.merged_runs} merged reads"
            if r.want_direct:
                if r.direct:
                    out += (f"; O_DIRECT {r.dio_reads} reads ({r.dio_bytes / 1e6:.1f} MB), buffered "
                            f"{r.buffered_reads} ({r.buffered_bytes / 1e6:.1f} MB)")
                    if getattr(r, "direct_to_slot", 0):
                        out += f", direct-to-slot {r.direct_to_slot}"
                    if getattr(r, "native_batches", 0):
                        out += (f" (native batches {r.native_batches}, {r.native_bytes / 1e6:.1f} MB, "
                                f"sync {r.native_sync_batches})")
                else:
                    out += f"; O_DIRECT fallback to buffered ({r.direct_reason})"
            if r.drop or r.dropped:
                out += f"; page cache dropped {r.dropped}"
        return out


class _Reads:
    """An expert pool's experts read past the page cache (``_native.FileReads``, direct): a batch's rows of each tensor
    of its layer's blocks (an expert's: its rows' range, the same for every expert of the tensor), the adjacent experts
    of a tensor in one read, into a staging buffer of ``BATCH`` experts at most, then packed from there with the blocks'
    rows rebased (``place``'s blocks of the staging buffer). Two buffers: a batch's reads start while the one before
    packs (``pack``'s next batch, its ``ahead``: the caller's next batch, read by a thread of its own). A decode step's
    misses: ``steps``' reads (``steps`` False: through the page cache, module docstring)."""

    BATCH = STAGE_BATCH

    def __init__(self, pool: ExpertPool, *, steps: bool = True):
        self.pool = pool
        files = pool.gguf.files
        self.files = _native.FileReads([p for p, _ in files], True, READ_THREADS)
        self.steps = self.files if steps else _native.FileReads([p for p, _ in files], False, READ_THREADS)
        self._maps = [(m.ctypes.data, m.size) for _, m in files]
        self._layers: dict[int, list[tuple]] = {}
        self._per = 0  # (an expert's staging bytes at most: its tensors' rows, each range's alignment slack)
        self._bufs = [np.empty(0, np.uint8)] * 2
        self._next = 0
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="expert-read", initializer=portable.start_cpus)
        self._ahead: tuple[int, tuple[int, ...], Future, dict] | None = None  # (layer, experts, the read, its views)

    def _layer(self, L: int) -> list[tuple]:
        """Layer L's blocks with their tensors: (region, block, [(key, stack start, rows, an expert's rows)])."""
        if L in self._layers:
            return self._layers[L]
        pool, E = self.pool, self.pool.E
        out = []
        if L not in pool._blocks:
            pool._blocks[L] = pool.img.expert_blocks(L)
        for r, x in pool._blocks[L]:
            ts, start = [], 0
            for t in x[10]:
                assert t.shape[0] % E == 0, (r.name, t.shape, E)
                at = t.ctypes.data
                f = next(i for i, (m, n) in enumerate(self._maps) if m <= at < m + n)
                n = t.shape[0] // E  # (an expert's rows: rows e n .. (e + 1) n - 1)
                ts.append(((f, at - self._maps[f][0], n * t.shape[1]), start, n, t.shape[1]))
                start += t.shape[0]
            out.append((r, x, ts))
        self._layers[L] = out
        per = sum(-(-k[2] // _native.FileReads.ALIGN) * _native.FileReads.ALIGN + _native.FileReads.ALIGN
                  for k in {k for _, _, ts in out for k, *_ in ts})
        if per > self._per:
            self._per = per
            self._bufs = [_aligned(self.BATCH * per) for _ in range(2)]
        return out

    def _read(self, L: int, experts: list[int], buf: np.ndarray, files: Any = None) -> dict:
        """Read layer L's experts (distinct ids) into buf by ``files`` (None: ``files``): {(tensor key, e): its rows'
        bytes}."""
        A = _native.FileReads.ALIGN
        keys = sorted({k for _, _, ts in self._layer(L) for k, *_ in ts})
        es = sorted(experts)
        reads, views, at = [], {}, 0
        for key in keys:
            f, off, per = key
            i = 0
            while i < len(es):  # (a run of adjacent experts: one read)
                j = i + 1
                while j < len(es) and es[j] == es[j - 1] + 1:
                    j += 1
                lo = off + es[i] * per
                a = lo // A * A
                n = -(-(off + es[j - 1] * per + per - a) // A) * A
                reads.append((f, a, n, at))
                for k in range(i, j):
                    b = at + lo - a + (k - i) * per
                    views[key, es[k]] = buf[b:b + per]
                at += n
                i = j
        assert at <= buf.size, (at, buf.size)
        (files or self.files).read(buf, np.array(reads, np.int64).reshape(-1, 4))
        return views

    def _start(self, L: int, experts: list[int]) -> tuple[Future, dict]:
        """Layer L's experts read into the next buffer by the read thread."""
        self._layer(L)
        buf = self._bufs[self._next]
        self._next ^= 1
        box: dict = {}
        return self._reader.submit(lambda: box.update(self._read(L, experts, buf))), box

    def pack(self, L: int, experts: list[tuple[int, int]], ahead: tuple[int, list[int]] | None = None, *,
             step: bool = False, **kw: Any) -> None:
        """``ExpertPool.pack``'s experts (e, at) of layer L, ``BATCH`` at a time (each batch's reads while the one before
        packs; the first one's taken from an ``ahead`` read of these experts), then ``ahead``'s read started (``step``:
        a decode step's misses, read by ``steps``)."""
        pool = self.pool
        batches = [experts[i:i + self.BATCH] for i in range(0, len(experts), self.BATCH)]
        want = [e for e, _ in batches[0]]
        if self._ahead is not None and self._ahead[0] == L and set(want) <= set(self._ahead[1]):
            job, views = self._ahead[2:]
        elif len(batches) == 1 and ahead is None:  # (a decode's misses: read here, no hand-off to the read thread)
            if self._ahead is not None:
                self._ahead[2].result()
            self._layer(L)  # (the buffers sized for its experts)
            buf = self._bufs[self._next]
            self._next ^= 1
            views, job = self._read(L, want, buf, self.steps if step else None), _DONE
        else:
            if self._ahead is not None:
                self._ahead[2].result()
            job, views = self._start(L, want)
        self._ahead = None
        for k, batch in enumerate(batches):
            job.result()
            got = views
            if k + 1 < len(batches):
                job, views = self._start(L, [e for e, _ in batches[k + 1]])
            elif ahead is not None and ahead[1]:
                job, views = self._start(*ahead)
                self._ahead = (ahead[0], tuple(ahead[1]), job, views)
            blocks = []
            for r, x, ts in self._layer(L):
                rel = r.offset - pool.first[L].offset  # (the region's first byte in a half)
                starts = np.array([t[1] for t in ts], np.int64)
                n = np.array([t[2] for t in ts], np.int64)
                local = np.concatenate([[0], np.cumsum(n)[:-1]])
                for e, at in batch:
                    rows = x[11][2 * e:2 * e + 2]
                    i = np.searchsorted(starts, rows, side="right") - 1
                    off = rows - starts[i] - e * n[i]
                    assert ((rows < 0) | ((off >= 0) & (off < n[i]))).all(), (r.name, e)
                    rows = np.where(rows >= 0, off + local[i], -1)
                    tensors = [got[t[0], e].reshape(t[2], t[3]) for t in ts]
                    blocks.append((*x[:8], at + rel, x[9], tensors, np.ascontiguousarray(rows), *x[12:]))
            _pack_tiles(pool.out, blocks, **kw)


_DONE: Future = Future()
_DONE.set_result(None)


def _aligned(n: int) -> np.ndarray:
    """n bytes at an address of a multiple of ``FileReads.ALIGN`` (a direct read's buffer)."""
    A = _native.FileReads.ALIGN
    b = np.empty(n + A, np.uint8)
    a = -b.ctypes.data % A
    return b[a:a + n]


class Cuts:
    """The decode step's host side at its cuts (``overlay.OverlayDevice.cuts``): before the step the probe words of
    every MoE layer's control packets zeroed (``begin``), at cut k layer ``layers[k]``'s packets read, its experts made
    resident and the packets' addresses rewritten (``cut``: ``_native.moe_pool_cut``, then the misses' packs). ``cp``:
    per layer the ACT buffer's offset of column 0's routing objects (a column's ``pitch`` bytes apart); ``slots``: the
    design's."""

    def __init__(self, pool: ExpertPool, dev: Any, cp: dict[int, int], pitch: int, slots: int, *,
                 les: dict[int, int] | None = None, a_chain: int = 1, a_packet: int | None = None):
        self.pool, self.dev = pool, dev
        self._slots = slots
        self.les = les  # (LES: per MoE layer its column 0's LES region in ACT, XB bytes a column; None: off)
        # (LES async: the sidecar path packs the missing pass on its own thread, submitted at the routing cut and waited
        # for at the next cut (before the missing pass is dispatched); the GGUF mapping path packs synchronously)
        self._les_async = les is not None and getattr(pool, "sidecar_reader", None) is not None
        self._pack_exec: ThreadPoolExecutor | None = None
        self._pack_fut: Future | None = None  # (the routing cut's job: waited at the pack cut)
        self._les_trace = settings.LES_TRACE.get()
        self._les_diag = bool(self._les_trace)
        self._les_file: Any = None  # (the trace's open file: opened at the first event)
        self._a_chain = a_chain  # (the columns whose chains take the first column's A stream: the design's a_chain)
        self._a_packet = a_packet  # (the A stream's packet id where packet-switched: the design's PACKET.get("A"))
        self._les_events: list[tuple[str, int]] = []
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
        # (LES: the routing objects' metadata's first word: per layer the expert object's metadata in the column's
        # routing objects (cp + c * pitch + 4 * rbuf_meta), the items at item_at, the templates at tpl_at; the missing
        # pass's region: the column's les at c * XB)
        self.les_at: dict[int, np.ndarray] = {}
        self.les_pk: dict[int, np.ndarray] = {}
        self.les_miss: dict[int, int] = {}  # (the LES layer whose cut packs its misses next: the routing cut set it)
        self.les_m: dict[int, int] = {}  # (its misses' count: ``pool.missed``' first m pairs)
        # (LES: the per-half A objects of a layer's expert: the gate / up and down tiles a half has)
        self.les_per: dict[int, int] = {}
        if les is not None:
            colb = np.arange(COLS, dtype=np.int64)
            for L in self.layers:
                gu, dn = pool.img.region(L, "exp_gu"), pool.img.region(L, "exp_down")
                hr = int((L, "exp_rot") in pool.img._index)
                self.les_per[L] = gu.n_rt * gu.n_kc + hr + dn.n_rt * dn.n_kc
                self.les_at[L] = (cp[L] + colb * pitch + 4 * MR.rbuf_meta(slots)) // 4  # (word of metadata block 0)
                self.les_pk[L] = (les[L] + colb * XB) // 4  # (word of the column's LES region)

    def begin(self) -> None:
        """Before a step: the prefill's last jobs done (``ExpertPool.settle``), every layer's probe words zeroed in
        DDR."""
        self.pool.settle()
        self.words[self.zero] = 0
        self.dev.flush_lines("ACT", self.zero * 4)

    def cut(self, k: int) -> None:
        """At cut k: layer ``layers[k]``'s packets once in DDR (polled), their experts resident, their addresses
        rewritten (and flushed). LES: cuts come in pairs per layer: the routing cut (``cut_les(L)``) and then the pack
        cut (``pack_les(L)``, the layer's misses packed while the NPU runs the resident pass)."""
        if self.les is not None:
            layer, kind = divmod(k, 2)
            if kind == 0:
                self.cut_les(self.layers[layer], k)
            else:
                self.pack_les(self.layers[layer])
            return
        L, pool = self.layers[k], self.pool
        pool.release()  # (the last cut's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        try:
            m, n = _native.moe_pool_cut(self.words, self.probe[L], self.len_w[L], self.base[L], pool.stride(L),
                                        pool.slot[L], pool.expert[L], pool.last[L], pool.clock, pool.missed, POLL_S)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        pool.served(L, n, m)

    def cut_les(self, L: int, k: int) -> None:
        """The LES routing cut of layer L (cut 2 k): the routing's control packets and metadata awaited in DDR (the
        probe words; ``_native.moe_pool_cut_les``): the routed experts served (the misses' slots allocated, nothing
        packed yet), the items split into the resident and the missing pass, both passes' metadata and control packets
        written (the resident pass's over the routing's objects, the missing pass's into the layer's LES region), the
        lines flushed. The misses are packed at the next cut (``pack_les``: while the NPU runs the resident pass)."""
        pool, S = self.pool, self._slots
        assert self.les is not None, "LES: the LES regions"
        self._les_events.append(("routing", L))
        pool.release()  # (the last layer's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        clock = pool.clock
        mi, item_w, meta_w = MR.max_items(S), MR.item_words(S), MR.les_meta_words(S)
        tpl, empty = MR.les_templates(S)
        em_at = (self.at[L] + MR.rbuf_meta(S)).ravel().astype(np.int64)
        les_at = self.les_pk[L].ravel().astype(np.int64)  # (word of the column's LES region)
        pk_at = self.at[L].ravel().astype(np.int64)  # (word of the column's packets)
        a_pkt = self._a_packet
        times = np.zeros(2, np.float64)
        try:
            mctr, nexp = _native.moe_pool_cut_les(self.words, self.probe[L], em_at, les_at, pk_at, self.base[L],
                                            pool.stride(L), pool.slot[L], pool.expert[L], pool.last[L], clock,
                                            pool.missed, meta_w, MR.item_at(S), item_w, mi, M_FLAGS, M_NITEM, M_NT,
                                            M_NTH, M_LES, 0, MR.tpl_at(S), tpl, empty, MR.les_pk_word(S), mi,
                                            MR.TASK2_AT if S == 8 else 0, self._a_chain, self.les_per[L],
                                            0 if a_pkt is None else txn.bd_packet_bits(a_pkt),
                                            np.asarray(MR.EXPERT_BDS, np.int64),
                                            txn.BD_USE_NEXT, txn.BD_VALID, txn.BD_BURST_512B, txn.BD_AXCACHE,
                                            txn.shim_lock_bits(release=(MR.LOCK_CH, 1)),
                                            MR._ctl(txn.QUEUE[txn.MM2S][0], 1), MR._ctl(txn.SHIM_LOCK0 + 16 * MR.LOCK_DONE, 1),
                                            MR._ctl(txn.SHIM_LOCK0 + 16 * MR.LOCK_CP, 1), POLL_S, times)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        pool.count(L, int(nexp), int(mctr))
        self.les_miss[L] = self.les_m[L] = int(mctr)
        # (the changed lines: the metadata (both passes), the packets (both passes))
        lines = []
        pk_word = MR.les_pk_word(S)
        for c in range(COLS):
            a, la = int(em_at[c]), int(les_at[c])
            pa = int(pk_at[c])
            lines += [np.arange(x * 4, (x + nn) * 4, 64) for x, nn in
                      ((a, meta_w), (la, MR.tpl_at(S)), (pa, tpl.size), (la + pk_word, tpl.size))]
        self.dev.flush_lines("ACT", np.concatenate(lines))
        self._les_event("routing", layer=L, poll_s=float(times[0]), work_s=float(times[1]), m=int(mctr), n=int(nexp))
        if mctr and self._les_async:
            # (the missing pass's packs from the routing cut on: the misses copied, the next cut's serve overwrites the
            # shared buffer; on the pack executor)
            if self._pack_exec is None:
                self._pack_exec = ThreadPoolExecutor(1, thread_name_prefix="les-pack")
            misses = pool.missed[:int(mctr)].copy()

            def job(L: int = L, misses: np.ndarray = misses) -> None:
                t0 = time.perf_counter()
                self.pool.demand_pack(L, misses)
                self._les_event("pack_done", layer=L, s=time.perf_counter() - t0)

            self._pack_fut = self._pack_exec.submit(job)
            self._les_event("pack_submit", layer=L, m=int(mctr))

    def pack_les(self, L: int) -> None:
        """The LES pack cut of layer L: its misses (the ``pool.missed``' first m pairs of the routing cut) packed into
        their slots while the NPU runs the resident pass; the file's pages given back at the next cut; the step's
        counters (``pool.served``' without the slots' changes)."""
        self._les_events.append(("pack", L))
        fut, self._pack_fut = self._pack_fut, None
        m = self.les_m.pop(L, 0)
        if fut is not None:  # (the async job of the routing cut: waited for before the missing pass is dispatched)
            t0 = time.perf_counter()
            fut.result()
            self._les_event("pack_wait", layer=L, s=time.perf_counter() - t0)
            return
        if m:
            t0 = time.perf_counter()
            self.pool.demand_pack(L, self.pool.missed[:m])
            self._les_event("pack_sync", layer=L, s=time.perf_counter() - t0, m=int(m))

    def _les_event(self, event: str, **fields: Any) -> None:
        """One line of the LES phase trace (``ARTLITE_LES_TRACE``: a JSONL file; t = perf_counter)."""
        if not self._les_diag:
            return
        rec = {"t": time.perf_counter(), "e": event}
        rec.update(fields)
        if self._les_file is None:
            self._les_file = open(self._les_trace, "a", encoding="utf-8", buffering=65536)  # noqa: SIM115 (kept open)
        self._les_file.write(json.dumps(rec, default=float) + "\n")

    def close(self) -> None:
        """The LES pack executor and the trace file given back (the overlay's close)."""
        if self._pack_fut is not None:
            self._pack_fut.result()
            self._pack_fut = None
        if self._pack_exec is not None:
            self._pack_exec.shutdown(wait=True)
            self._pack_exec = None
        if self._les_file is not None:
            self._les_file.close()
            self._les_file = None


# the header words of a control task's writes (``route.packet_words``: per BD two writes of a stream header and a
# control header, then the push's and the lock's)
_HEADERS = tuple(sorted({12 * i + j for i in range(MR.MAX_ITEMS) for j in (0, 1, 6, 7)} | {60, 61, 63, 64}))
assert max(_HEADERS) < MR.PACKET_WORDS

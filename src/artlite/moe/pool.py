"""An exact expert pool: an MoE model whose weight image holds C of each layer's E experts (``decode.image``'s ``pool``)
and packs the others from the model file when a token routes to them. Every routed expert runs, from its slot, so the
outputs are the resident image's bit for bit; the image takes C / E of the experts' memory (Qwen4-35B-A3B UD-IQ4_XS at
128 of 256 slots: 11.24 GB instead of 20.13).

The decode (``moe.mailbox``): after each MoE layer's routing the array waits, inside the step's one dispatch. The host
reads the routing's items in DDR (each column's experts), makes the experts resident (a per-layer LRU over the slots, a
missing expert packed from the file into the least recently used slot that the step does not use), writes their slots'
addresses into the layer's control packets and lets the array go on (``_native.PoolMailbox``). A layer whose experts are
all resident costs ~2 us on Strix Halo, a miss its pack besides (~0.15 ms from the page cache).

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

A drafter's verify step of S tokens routes all of them before its wait: the union of their experts is served (more than
4 tokens: two control tasks a column). An MTP block (``qwen35.draft``) holds its MoE layer's experts in a pool of its
own with the same C and no staging area (``decode.image``'s ``STAGING``: its prompt's records run no experts), its draft
steps wait after their routing as the model's steps do. Qwen4 35B-A3B UD-IQ4_XS at 128 slots decodes a 1K prompt's reply
at 96% of the resident image's speed, 94% with its MTP block and 96% with its DFlash2 drafter.

A pack reads its experts' rows one of three ways (``read_modes``). Through the file's mapping (Linux): from the page
cache an expert packs in ~0.10 ms in a chunk's batch and ~0.15 ms alone in a decode step. The layer's tensors' pages are
given back after (``GGUFFile.release``: whole tensors, as a page fault maps the pages around the expert's too), so the
process's RSS does not grow with the experts it read. The page cache may lose the experts to other programs (a second
model loaded beside this one), so the packs ask for the pages ahead, a long prompt's a batch before each pack
(``_ask``): on an SSD that reads 0.9 GB/s an 8K prompt whose experts are all on the disk takes 10.6 s instead of 15.3,
page fault by page fault, one of 60 - 1024 tokens 26 - 31% less and a decode step 14%; from the page cache as long as
without.

By reads of its own (``_Reads``: ``_native.FileReads``, the adjacent experts of a tensor in one read) into a staging
buffer, then packed from there: past the page cache where the file's experts exceed 1.2 times the available memory
(llama.cpp's MoE cache's rule: the page cache could not keep them; a decode miss ~1.1 ms on Strix Halo's SSD, a prefill
visit's 128 experts ~78 ms), a decode step's misses and a short chunk's experts only where those that no slot holds
exceed it too. Else these few go through the page cache, which then keeps them: on a machine of 32 GB with a pool of 16
GB, the decode is 2% faster over a 584-token reply after a 32K prompt, and more as the session goes on.

Windows always reads through its file cache: giving a mapping's pages back takes ~1 ms a miss there, and a read past the
cache is no faster even where the disk holds the expert (~1.5 ms; ~0.3 from the cache). On Linux such a miss takes a
fifth longer than the mapping's beside the running array (it packs what it has just copied), a prompt 1 - 3%; from the
disk it is 5 - 15% faster."""

import itertools
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import _native, portable, settings
from ..decode.image import pack_tiles
from ..gguf_model import GGUFFile

# a miss's pack: one expert's tiles (1.78 MB of UD-IQ4_XS) in items of 64 rows on up to 12 threads, one a core
# (Strix Halo: ~0.05 ms)
PACK_THREADS, PACK_ROWS = max(1, min(12, (os.cpu_count() or 2) // 2)), 64
STAGE_BATCH = 16  # (a prefill visit's packs ahead in batches of 16 experts, 28 MB of UD-IQ4_XS: ~2 ms on Strix Halo)
AHEAD_TOKENS = 320  # (a chunk of fewer valid tokens packs a visit's experts at its routing, only those it uses:
# faster below ~320 tokens on Strix Halo, as a short chunk uses few experts that the slots do not hold)
READ_THREADS = 8  # (direct reads: Strix Halo's SSD reads as fast with 8 threads as with 16 or 32)
GROUP_CHUNKS = 2  # (a prompt's chunks of ``AHEAD_TOKENS`` at least run layer-major in groups of this many: each
# visit's experts packed once per group, ``chunk``'s ``routings``; Qwen4 in 16 GiB, its file read past the file cache: a
# 32K prompt 26.9 s instead of 32.4; groups of 4 another 1-2% faster, their copies of the carried buffers 4 slots, the
# decode 2% slower)
COLD_RATE = 2e9  # (bytes / s: experts packed slower than this came from the disk, ``_ask``; from the file cache Strix Halo
# packs one alone at 11e9, its SSD gives 1.3e9 page fault by page fault)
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


MAPPED, CACHED, DIRECT = "mapped", "cached", "direct"  # (how a pool reads experts: ``read_modes``)


def read_modes(image: Any, gguf: GGUFFile) -> tuple[str, str]:
    """How a pool (``image``) reads a prompt's experts, a layer's at a time, and the few that a decode step misses or a
    short chunk uses (``settings.DIRECT_IO``): through the file's mapping (``MAPPED``), or by reads of its own
    (``_Reads``) through the system's file cache (``CACHED``) or past it (``DIRECT``). auto, on Windows: ``CACHED``; on
    Linux ``MAPPED``, but where the file's experts exceed ``DIRECT_ROOM`` times the available memory
    (``portable.available_memory``, measured once the image is allocated) ``DIRECT``, the few ``CACHED`` as long as the
    experts that no slot holds do not exceed it."""
    mode = settings.DIRECT_IO.get()
    if mode in ("0", "1"):
        return (DIRECT, DIRECT) if mode == "1" else (MAPPED, MAPPED)
    if mode != "auto":
        raise ValueError(f"{settings.DIRECT_IO.name}={mode!r}: auto, 0 or 1")
    if portable.WINDOWS:
        return CACHED, CACHED
    free = portable.available_memory()
    names = {t for r in image.slabs for b in r.blocks for t in b.tensors}
    experts, E = sum(gguf.tensor_info[t][3] or 0 for t in names), image.slabs[0].cols // 2
    if free is None or experts <= DIRECT_ROOM * free:
        return MAPPED, MAPPED
    return DIRECT, DIRECT if experts * (E - image.pool) / E > DIRECT_ROOM * free else CACHED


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

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int):
        """(how the experts are read: ``read_modes``)"""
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
        self._blocks: dict[int, list] = {}
        self._mapped: set[int] = set()  # (layers whose packs left the file's pages mapped: ``release``)
        # (the experts whose pages were asked for and, as far as the packs tell, are in the file cache since: ``_ask``)
        self._asked = {L: np.zeros(self.E, bool) for L in self.layers}
        self._tensors = {L: sorted({t for r in image.slabs if r.layer == L for b in r.blocks for t in b.tensors})
                         for L in self.layers}
        # (the decode's expert uses, those missed, its packs' seconds; the prefill's experts packed into the ring, into
        # slots, the worker's seconds, the host's waits for it)
        self.uses = self.misses = self.staged = self.slotted = 0
        self.void = 0  # (the decode's runs of a step that did not count, ``moe.mailbox``)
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
        self.modes = read_modes(image, gguf)  # (a prompt's experts, a step's or a short chunk's few)
        own = set(self.modes) - {MAPPED}
        self.reads = _Reads(self, own) if own else None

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
        """Pack layer L's experts (e, at) into the runs at byte ``at`` of the image (``few``: in ``PACK_THREADS``
        threads and items of ``PACK_ROWS``, else one thread a core), then give the file's pages they were read from back
        (module docstring; ``release`` False: at the next ``release``). ``ahead``: a layer's experts packed next, whose
        reads start while these pack (through the mapping: their pages asked for, ``_ask``). ``step``: a decode step's
        misses or a short chunk's experts (read their own way: ``read_modes``). Returns its seconds."""
        if not experts:
            return 0.0
        t0 = time.perf_counter()
        kw = {"threads": PACK_THREADS, "item_rows": PACK_ROWS} if few else {}
        mode = self.modes[1 if step else 0]
        if mode != MAPPED:
            self.reads.pack(L, experts, ahead, mode=mode, **kw)
            return time.perf_counter() - t0
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        t1 = time.perf_counter()
        self._ask(L, [e for e, _ in experts])
        if ahead is not None:
            self._ask(*ahead)
        pack_tiles(self.out, self.img.place(self._blocks[L], experts), **kw)
        if time.perf_counter() - t1 > len(experts) * self.img.run_bytes / COLD_RATE:
            for asked in self._asked.values():
                asked[:] = False
        self._mapped.add(L)
        if release:
            self.release()
        return time.perf_counter() - t0

    def _ask(self, L: int, experts: list[int]) -> None:
        """Ask for the pages of layer L's experts at once: read from the disk ahead of the pack instead of page fault by
        page fault. Only those not asked for before: for pages that the file cache holds that takes 0.01 ms an expert in a
        prompt's batch and 0.03 in a decode step, 4 - 7% of a prompt of 60 - 200 tokens. The cache may lose them to other
        programs: a pack as slow as the disk (``COLD_RATE``) forgets what was asked for, and a long prompt's visits,
        whose packs run ahead of the NPU, always ask (``_pack_visit``)."""
        asked = self._asked[L]
        if new := [e for e in experts if not asked[e]]:
            for name in self._tensors[L]:
                self.gguf.willneed(name, new, self.E)
            asked[new] = True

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

    def served(self, L: int, n: int, m: int) -> None:
        """A step's n experts of layer L have slots (``moe.mailbox``), m of them missed: those (``missed``' first m pairs:
        expert, slot) packed, the file's pages given back at the next ``release``."""
        self.uses += n
        if m:
            self.misses += m
            self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in self.missed[:m]],
                                       release=False, step=True)

    def forget(self, L: int) -> None:
        """The slots that layer L's experts took last are empty: a step given up meanwhile may not have packed them."""
        at = np.flatnonzero(self.last[L] == self.clock)
        e = self.expert[L][at]
        self.slot[L][e[e >= 0]] = -1
        self.expert[L][at], self.last[L][at] = -1, 0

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
        if counts is None:
            self._asked[L][fill] = self._asked[L][rest] = False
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
        nxt = v.packs[i1:i1 + STAGE_BATCH] if counts is None else []  # (the next batch's reads ahead)
        self.pack(v.L, v.packs[i0:min(i1, v.fills)] + rest, few=False,
                  ahead=(v.L, [e for e, _ in nxt]) if nxt else None, step=not self._early)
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
        prompt, step = (m == DIRECT and self.reads is not None and self.reads.files[m].direct for m in self.modes)
        how = (" (direct reads)" if step else " (direct reads, a step's misses through the file cache)" if prompt else
               "" if self.reads is None else " (reads through the file cache)")
        out = (f"experts in {self.C} slots of {self.E}{how}: decode {hit:.1%} of {self.uses} uses resident, "
               f"{self.misses} packed in {self.decode_s:.2f} s")
        out += f", {self.void} runs of a step too long for the array's waits and repeated" if self.void else ""
        return out + (f"; prefill {self.staged} staged and {self.slotted} into slots in {self.prefill_s:.2f} s, waited "
                      f"for {self.wait_s:.2f} s" if prefill else "")


@dataclass(slots=True)
class _Layer:
    """A layer's blocks (``decode.image``'s ``expert_blocks``) as an expert's rows alone in memory take them: ``tensors``
    (file, offset, bytes of an expert's rows), each once; ``blocks``: (the ``pack_tiles`` block's fields before its
    offset, the block's first byte in a half, its column stride, its tensors as (index in ``tensors``, rows, row bytes),
    the expert's rows in their stack, the fields after)."""

    tensors: list[tuple[int, int, int]]
    blocks: list[tuple[tuple, int, int, list[tuple[int, int, int]], np.ndarray, tuple]]


class _Reads:
    """An expert pool's experts by reads of its own (``_native.FileReads``: ``CACHED``, ``DIRECT``): a batch's rows of
    each tensor of its layer's blocks, the adjacent experts of a tensor in one read, into a staging buffer of ``BATCH``
    experts at most, then packed from there. Two buffers: a batch's reads start while the one before packs (``pack``'s
    next batch, its ``ahead``: the caller's next batch, read by a thread of its own)."""

    BATCH = STAGE_BATCH

    def __init__(self, pool: ExpertPool, modes: set[str]):
        self.pool = pool
        files = pool.gguf.files
        self.files = {m: _native.FileReads([p for p, _ in files], m == DIRECT, READ_THREADS) for m in modes}
        self._maps = [(m.ctypes.data, m.size) for _, m in files]
        self._layers: dict[int, _Layer] = {}
        self._per = 0  # (an expert's staging bytes at most: its tensors' rows, each range's alignment slack)
        self._bufs = [np.empty(0, np.uint8)] * 2
        self._next = 0
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="expert-read", initializer=portable.start_cpus)
        self._ahead: tuple[int, set[int], Future] | None = None  # (layer, experts, the read: ``_read``'s result)

    def _layer(self, L: int) -> _Layer:
        if L in self._layers:
            return self._layers[L]
        E, first = self.pool.E, self.pool.first[L].offset
        index: dict[tuple[int, int, int], int] = {}
        blocks = []
        for r, x in self.pool.img.expert_blocks(L):
            ts, starts, start = [], [], 0
            for t in x[10]:
                assert t.shape[0] % E == 0, (r.name, t.shape, E)
                at = t.ctypes.data
                f = next(i for i, (m, n) in enumerate(self._maps) if m <= at < m + n)
                n = t.shape[0] // E  # (an expert's rows: rows e n .. (e + 1) n - 1)
                key = (f, at - self._maps[f][0], n * t.shape[1])
                ts.append((index.setdefault(key, len(index)), n, t.shape[1]))
                starts.append(start)
                start += t.shape[0]
            # (expert 0's two halves; expert e's are the same rows of the tensors, e n further)
            n, rows = np.array([t[1] for t in ts]), x[11][:2]
            i = np.searchsorted(starts, rows, side="right") - 1
            assert np.array_equal(x[11][2 * E - 2:2 * E], np.where(rows >= 0, rows + (E - 1) * n[i], -1)), r.name
            rows = np.where(rows >= 0, rows - np.array(starts)[i] + (np.cumsum(n) - n)[i], -1)
            blocks.append((x[:8], r.offset - first, x[9], ts, np.ascontiguousarray(rows), x[12:]))
        A = _native.FileReads.ALIGN
        per = sum(-(-n // A) * A + A for _, _, n in index)
        if per > self._per:
            self._per = per
            self._bufs = [_aligned(self.BATCH * per) for _ in range(2)]
        self._layers[L] = _Layer(list(index), blocks)
        return self._layers[L]

    def _buffer(self) -> np.ndarray:
        self._next ^= 1
        return self._bufs[self._next]

    def _read(self, L: int, experts: list[int], buf: np.ndarray, *,
              mode: str) -> tuple[np.ndarray, dict[int, list[int]]]:
        """Read layer L's experts (distinct ids) into buf: buf, and where each expert's rows of the layer's tensors lie
        in it."""
        A = _native.FileReads.ALIGN
        es = sorted(experts)
        cuts = [0, *(i for i in range(1, len(es)) if es[i] != es[i - 1] + 1), len(es)]
        runs = [(es[i], j - i) for i, j in itertools.pairwise(cuts)]  # (adjacent experts: one read)
        where: dict[int, list[int]] = {e: [] for e in es}
        reads, at = [], 0
        for f, off, n in self._layer(L).tensors:
            for e0, m in runs:
                lo = off + e0 * n
                a = lo // A * A
                size = -(-(lo + m * n - a) // A) * A
                reads.append((f, a, size, at))
                for k in range(m):
                    where[e0 + k].append(at + lo - a + k * n)
                at += size
        assert at <= buf.size, (at, buf.size)
        self.files[mode].read(buf, np.array(reads, np.int64))
        return buf, where

    def _start(self, L: int, experts: list[int], mode: str) -> Future:
        """Layer L's experts read into the next buffer by the read thread (``_read``'s result)."""
        self._layer(L)  # (the buffers sized for its experts)
        return self._reader.submit(self._read, L, experts, self._buffer(), mode=mode)

    def pack(self, L: int, experts: list[tuple[int, int]], ahead: tuple[int, list[int]] | None = None, *,
             mode: str, **kw: Any) -> None:
        """``ExpertPool.pack``'s experts (e, at) of layer L, ``BATCH`` at a time (each batch's reads while the one before
        packs; the first one's taken from an ``ahead`` read of these experts), then ``ahead``'s read started."""
        layer = self._layer(L)
        batches = [experts[i:i + self.BATCH] for i in range(0, len(experts), self.BATCH)]
        want = [e for e, _ in batches[0]]
        held, self._ahead = self._ahead, None
        job: Future | None = None
        if held is not None and held[0] == L and held[1].issuperset(want):
            job = held[2]
        else:
            if held is not None:
                held[2].result()  # (its buffer free)
            if len(batches) > 1 or ahead is not None:
                job = self._start(L, want, mode)
        # (without a job: a decode's misses, read here, no hand-off to the read thread)
        buf, where = job.result() if job is not None else self._read(L, want, self._buffer(), mode=mode)
        for k, batch in enumerate(batches):
            if k:
                buf, where = job.result()
            if k + 1 < len(batches):
                job = self._start(L, [e for e, _ in batches[k + 1]], mode)
            elif ahead is not None and ahead[1]:
                self._ahead = (ahead[0], set(ahead[1]), self._start(*ahead, mode))
            blocks = []
            for head, rel, stride, ts, rows, tail in layer.blocks:
                for e, at in batch:
                    tensors = [buf[(b := where[e][i]):b + n * w].reshape(n, w) for i, n, w in ts]
                    blocks.append((*head, at + rel, stride, tensors, rows, *tail))
            pack_tiles(self.pool.out, blocks, **kw)


def _aligned(n: int) -> np.ndarray:
    """n bytes at an address of a multiple of ``FileReads.ALIGN`` (a direct read's buffer)."""
    A = _native.FileReads.ALIGN
    b = np.empty(n + A, np.uint8)
    a = -b.ctypes.data % A
    return b[a:a + n]

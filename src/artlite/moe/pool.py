"""An exact expert pool: an MoE model whose weight image holds C of each layer's E experts (``decode.image``'s ``pool``)
and packs the others from the model file when a token routes to them. Every routed expert runs, from its slot, so the
outputs are the resident image's bit for bit; the image takes C / E of the experts' memory (Qwen4-35B-A3B UD-IQ4_XS at
128 of 256 slots: 11.24 GB instead of 20.13).

The decode (``moe.mailbox``): after each MoE layer's routing the array waits, inside the step's one dispatch. The host
reads the routing's items in DDR (each column's experts), makes the experts resident (a per-layer LRU over the slots, a
missing expert packed from the file into the least recently used slot that the step does not use), writes their slots'
addresses into the layer's control packets and lets the array go on (``_native.PoolMailbox``). A layer whose experts are
all resident costs ~2 us on Strix Halo, a miss its pack besides (~0.16 ms from the page cache).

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

A pack reads the tensors' rows through the file's mapping (from the page cache, else the disk) and gives the layer's
tensors' pages back after (``GGUFFile.release``: whole tensors, as a page fault maps the pages around the expert's too):
the process's RSS does not grow with the experts it read. From the page cache an expert packs in ~0.12 ms in a chunk's
batch and ~0.16 ms alone in a decode step. The page cache may lose the experts to other programs (a second model loaded
beside this one), so the packs ask for the pages ahead, a long prompt's a batch before each pack (``_ask``): on an SSD
that reads 0.9 GB/s an 8K prompt whose experts are all on the disk takes 10.6 s instead of 15.3, page fault by page
fault, one of 60 - 1024 tokens 26 - 31% less and a decode step 14%; from the page cache as long as without.

Where the file's experts exceed 1.2 times the available memory (llama.cpp's MoE cache's rule: the page cache could not
keep them; ``settings.DIRECT_IO``), the experts are read past the page cache instead (``_Reads``: ``_native.FileReads``'
direct reads of the experts' rows into a staging buffer, the adjacent experts of a tensor in one read, then packed from
there; a decode miss ~1.1 ms on Strix Halo's SSD, the pages faulted in through the mapping ~1.5 ms; a prefill visit's 128
experts ~70 ms, 3.1 GB/s). A decode step's misses are read past it only where the experts that no slot holds exceed it
too; else the same reads go through the page cache, which then keeps the experts the steps miss (``_Reads.steps``). On a
machine of 32 GB with a pool of 16 GB, the misses through the cache make the decode 2% faster over a 584-token reply
after a 32K prompt, and more as the session goes on; a prompt's staging through the cache took 1.35x as long cold, so it
stays direct."""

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
# (Strix Halo: ~0.17 ms from the page cache; 8 threads of 128 rows ~0.22)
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


def direct_reads(image: Any, gguf: GGUFFile) -> tuple[bool, bool]:
    """Whether a pool (``image``) reads its experts past the page cache: a prompt's, a decode step's misses
    (``settings.DIRECT_IO``; auto: where the file's experts exceed ``DIRECT_ROOM`` times the available memory,
    ``portable.available_memory``, measured once the image is allocated; a step's misses only where those that no slot
    holds exceed it too)."""
    mode = settings.DIRECT_IO.get()
    if mode in ("0", "1"):
        return mode == "1", mode == "1"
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


@dataclass
class _Group:
    """Equal-stride MoE layers sharing G = len(layers) * C slots in the image (``ExpertPool``):
    ``offsets`` (G,) byte offsets in ``out``, ``slot`` (L, E) group slot index or -1, ``owner_layer`` and
    ``owner_expert`` (G,) -1 when empty, ``last`` (G,) access clock, ``dirty``: queues need ``PoolMailbox.sync``."""

    id: int
    layers: list[int]
    index: dict[int, int]
    stride: int
    offsets: np.ndarray
    slot: np.ndarray
    owner_layer: np.ndarray
    owner_expert: np.ndarray
    last: np.ndarray
    dirty: bool = True


class ExpertPool:
    """The slots of a pooled image (``image.pool`` C per MoE layer, shared across equal-stride layers) in its buffer
    ``out`` (uint8; ``base``: its device address): which (layer, expert) each slot holds, an access clock per slot,
    the packs."""

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int):
        """(the experts read past the page cache, ``_Reads``, or through it: ``direct_reads``)"""
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.C, self.E = image.pool, image.slabs[0].cols // 2
        self.layers = list(dict.fromkeys(r.layer for r in image.slabs))
        self.first = {L: next(r for r in image.slabs if r.layer == L) for L in self.layers}  # (a layer's slab base)
        by_stride: dict[int, list[int]] = {}
        for L in self.layers:
            by_stride.setdefault(self.first[L].col_stride, []).append(L)
        self.groups: list[_Group] = []
        self._group: dict[int, _Group] = {}
        for gid, (stride, ls) in enumerate(by_stride.items()):
            G = len(ls) * self.C
            offsets = np.concatenate([
                self.first[L].offset + 2 * np.arange(self.C, dtype=np.int64) * stride for L in ls
            ])
            g = _Group(
                id=gid, layers=ls, index={L: i for i, L in enumerate(ls)}, stride=stride, offsets=offsets,
                slot=np.full((len(ls), self.E), -1, np.int64), owner_layer=np.full(G, -1, np.int64),
                owner_expert=np.full(G, -1, np.int64), last=np.zeros(G, np.int64),
            )
            self.groups.append(g)
            for L in ls:
                self._group[L] = g
        self.slot = {L: self._group[L].slot[self._group[L].index[L]] for L in self.layers}  # (each expert's group slot)
        self.clock = 0
        self.missed = np.empty((min(self.E, max(g.offsets.size for g in self.groups)), 2), np.int64)  # (expert, slot)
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
        prompt, steps = direct_reads(image, gguf)
        self.reads = _Reads(self, steps=steps) if prompt else None
        if self.reads is not None and not self.reads.files.direct:  # (a file system without direct reads: the mapping)
            self.reads = None

    def slot_at(self, L: int, s: int) -> int:
        """Group slot s's run in the image (byte offset)."""
        return int(self._group[L].offsets[s])

    def home_slot(self, L: int, local: int) -> int:
        """Layer L's local slot ``local`` (0 .. C - 1) as a group slot index."""
        return self._group[L].index[L] * self.C + local

    def experts(self, L: int) -> np.ndarray:
        """Resident expert ids currently held by layer L (in slot order)."""
        g = self._group[L]
        return g.owner_expert[g.owner_layer == g.index[L]]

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
        misses (past the page cache: ``_Reads``' ``steps``). Returns its seconds."""
        if not experts:
            return 0.0
        t0 = time.perf_counter()
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        kw = {"threads": PACK_THREADS, "item_rows": PACK_ROWS} if few else {}
        if self.reads is not None:
            self.reads.pack(L, experts, ahead, step=step, **kw)
            return time.perf_counter() - t0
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
        g = self._group[L]
        i = g.index[L]
        at = np.flatnonzero((g.owner_layer == i) & (g.last == self.clock))
        e = g.owner_expert[at]
        g.slot[i, e[e >= 0]] = -1
        g.owner_layer[at], g.owner_expert[at], g.last[at] = -1, -1, 0
        g.dirty = True

    def _rebalance_for_prefill(self) -> None:
        """Ensure every layer in a shared group has at most C resident slots before a prefill chunk starts, so each
        layer can fill up to C slots and its non-resident experts always fit in the E - C staging ring."""
        for g in self.groups:
            if len(g.layers) == 1:
                continue
            changed = False
            for i in range(len(g.layers)):
                owned = np.flatnonzero(g.owner_layer == i)
                over = len(owned) - self.C
                if over <= 0:
                    continue
                # Evict coldest slots first (ties: non-home slots before home slots).
                home = (owned >= i * self.C) & (owned < (i + 1) * self.C)
                drop = owned[np.lexsort((home, g.last[owned]))][:over]
                e = g.owner_expert[drop]
                g.slot[i, e[e >= 0]] = -1
                g.owner_layer[drop], g.owner_expert[drop], g.last[drop] = -1, -1, 0
                changed = True
            if changed:
                g.dirty = True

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
        if self._early:
            self._rebalance_for_prefill()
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

    def _free_for(self, g: _Group, i: int, need: int) -> np.ndarray:
        """Up to ``need`` empty group slots for local layer ``i``, preferring its home slab."""
        if need <= 0:
            return np.empty(0, np.int64)
        all_empty = np.flatnonzero(g.owner_layer < 0)
        home = (all_empty >= i * self.C) & (all_empty < (i + 1) * self.C)
        return np.concatenate([all_empty[home], all_empty[~home]])[:need]

    def _pack_visit(self, k: int, counts: np.ndarray | None = None) -> None:
        """Visit k's experts that the slots do not hold (in id order; a layer never filled: its empty slots take the
        lowest ids first) packed into the ring's half k % 2 by the worker (``counts``: the visit's routing known, only
        the experts it uses, into the empty slots first), in batches of ``STAGE_BATCH`` while its routing is not known
        (``_stage``)."""
        L = self._visits[k]
        g = self._group[L]
        i = g.index[L]
        slot = g.slot[i]
        have = int((g.owner_layer == i).sum())
        empty = self._free_for(g, i, max(0, self.C - have))
        fill = np.flatnonzero(slot < 0)
        if counts is not None:  # (the routing known: only experts it uses fill the empty slots)
            fill = fill[counts[fill] > 0]
        fill = fill[:len(empty)]
        empty = empty[:len(fill)]
        if len(fill):
            g.owner_layer[empty], g.owner_expert[empty], slot[fill] = i, fill, empty
            g.dirty = True
        rest = np.flatnonzero(slot < 0)
        if counts is not None and len(rest) > self.E - self.C:
            rest = rest[counts[rest] > 0]
            over = len(rest) - (self.E - self.C)
            if over > 0:  # (a short chunk routing > E - C non-resident experts: reclaim `over` cold slots from g)
                busy = {i, *(g.index[v.L] for v in self._pending.values() if self._group[v.L] is g)}
                cands = np.flatnonzero((g.owner_layer >= 0) & ~np.isin(g.owner_layer, list(busy)))
                counts_l = np.bincount(g.owner_layer[g.owner_layer >= 0], minlength=len(g.layers))
                surplus = counts_l[g.owner_layer[cands]] <= self.C  # (prefer layers with > C slots first)
                take = cands[np.lexsort((g.last[cands], surplus))][:over]
                old_l, old_e = g.owner_layer[take], g.owner_expert[take]
                g.slot[old_l, old_e] = -1
                extra, rest = rest[:over], rest[over:]
                g.owner_layer[take], g.owner_expert[take], slot[extra] = i, extra, take
                fill = np.concatenate([fill, extra])
                g.dirty = True
        at = np.empty(self.E, np.int64)
        if counts is None:
            self._asked[L][fill] = self._asked[L][rest] = False
        held = np.flatnonzero(slot >= 0)
        at[held] = g.offsets[slot[held]]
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
                  ahead=(v.L, [e for e, _ in nxt]) if nxt else None)
        return time.perf_counter() - t0

    def _settle(self, k: int) -> None:
        """Visit k's experts have run: layer L's slots take its C most used (ties: resident first, then the lower id),
        each new one copied by the worker from its run in the ring into the slot of no wanted expert (empty ones first,
        then the least recently used); the slots' clocks follow the counts (the most used, the most recent)."""
        v = self._pending.pop(k)
        L, at, counts = v.L, v.at, v.counts
        g = self._group[L]
        i = g.index[L]
        slot = g.slot[i]
        my = np.flatnonzero(g.owner_layer == i)
        if len(my) < self.C:
            my = np.concatenate([my, self._free_for(g, i, self.C - len(my))])
        used = np.flatnonzero(counts > 0)
        want = used[np.lexsort((slot[used] < 0, -counts[used]))][:len(my)]  # (stable: equal keys keep the id order)
        new = want[slot[want] < 0]
        cand = my[~np.isin(g.owner_expert[my], want)]  # (slots of no wanted expert: empty, then least recent)
        free = cand[np.argsort(np.where(g.owner_layer[cand] >= 0, g.last[cand], -1), kind="stable")][:len(new)]
        old = g.owner_expert[free]
        slot[old[old >= 0]] = -1
        g.owner_layer[free], g.owner_expert[free], slot[new] = i, new, free
        g.last[slot[want[::-1]]] = self.clock + 1 + np.arange(len(want))  # (the least used first)
        self.clock += 1 + len(want)
        self.slotted += len(new)
        g.dirty = True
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
        out += f", {self.void} runs of a step too long for the array's waits and repeated" if self.void else ""
        return out + (f"; prefill {self.staged} staged and {self.slotted} into slots in {self.prefill_s:.2f} s, waited "
                      f"for {self.wait_s:.2f} s" if prefill else "")


class _Reads:
    """An expert pool's experts read through ``_native.FileReads``: a batch's rows of each tensor of its layer's blocks
    (an expert's: its rows' range, the same for every expert of the tensor), the adjacent experts of a tensor in one
    read, into a staging buffer of ``BATCH`` experts at most, then packed from there with precomputed rebased block
    rows. Two buffers: a prefill batch's reads start while the one before packs (``pack``'s next batch, its ``ahead``:
    the caller's next batch, read by a thread of its own). A single-batch decode miss streams tensor groups via
    ``FileReads.stream`` so each completed component packs while remaining reads are still in flight (``steps``: direct
    or buffered)."""

    BATCH = STAGE_BATCH

    def __init__(self, pool: ExpertPool, *, steps: bool = True):
        self.pool = pool
        files = pool.gguf.files
        self.files = _native.FileReads([p for p, _ in files], True, READ_THREADS)
        self.steps = self.files if steps else _native.FileReads([p for p, _ in files], False, READ_THREADS)
        self._maps = [(m.ctypes.data, m.size) for _, m in files]
        self._layers: dict[int, tuple[list[tuple], list[tuple[int, int, int]], list[tuple[list[tuple[int, int, int]], list[tuple]]]]] = {}
        self._per = 0  # (an expert's staging bytes at most: its tensors' rows, each range's alignment slack)
        self._bufs = [np.empty(0, np.uint8)] * 2
        self._next = 0
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="expert-read", initializer=portable.start_cpus)
        self._ahead: tuple[int, tuple[int, ...], Future, dict] | None = None  # (layer, experts, the read, its views)

    def _layer(self, L: int) -> tuple[list[tuple], list[tuple[int, int, int]], list[tuple[list[tuple[int, int, int]], list[tuple]]]]:
        """Layer L's precomputed blocks (with rebased per-expert row tables), sorted unique tensor keys, and
        disjoint tensor-key components ordered fewest tensors first for streamed decode packing."""
        if L in self._layers:
            return self._layers[L]
        pool, E = self.pool, self.pool.E
        out = []
        if L not in pool._blocks:
            pool._blocks[L] = pool.img.expert_blocks(L)
        first_off = pool.first[L].offset
        for r, x in pool._blocks[L]:
            ts, start = [], 0
            for t in x[10]:
                assert t.shape[0] % E == 0, (r.name, t.shape, E)
                at = t.ctypes.data
                f = next(i for i, (m, n) in enumerate(self._maps) if m <= at < m + n)
                n = t.shape[0] // E  # (an expert's rows: rows e n .. (e + 1) n - 1)
                ts.append(((f, at - self._maps[f][0], n * t.shape[1]), start, n, t.shape[1]))
                start += t.shape[0]
            rel = r.offset - first_off  # (the region's first byte in a half)
            starts = np.array([t[1] for t in ts], np.int64)
            counts = np.array([t[2] for t in ts], np.int64)
            local = np.concatenate([[0], np.cumsum(counts)[:-1]])
            rows_all = x[11].reshape(E, 2, -1)
            idx = np.searchsorted(starts, rows_all, side="right") - 1
            e_col = np.arange(E, dtype=np.int64)[:, None, None]
            off = rows_all - starts[idx] - e_col * counts[idx]
            assert ((rows_all < 0) | ((off >= 0) & (off < counts[idx]))).all(), r.name
            rebased = np.ascontiguousarray(np.where(rows_all >= 0, off + local[idx], -1))
            row_of = (rebased[0],) if bool((rebased == rebased[0]).all()) else tuple(
                np.ascontiguousarray(rebased[e]) for e in range(E)
            )
            t_spec = [(t[0], t[2], t[3]) for t in ts]
            out.append((x[:8], x[9], x[12:], t_spec, rel, row_of))
        keys = sorted({k for _, _, _, t_spec, _, _ in out for k, _, _ in t_spec})
        comps: list[tuple[set[tuple[int, int, int]], list[tuple]]] = []
        for blk in out:
            bkeys = {k for k, _, _ in blk[3]}
            hit = [i for i, (ck, _) in enumerate(comps) if ck & bkeys]
            if not hit:
                comps.append((set(bkeys), [blk]))
            else:
                i0 = hit[0]
                comps[i0][0].update(bkeys)
                comps[i0][1].append(blk)
                for i in reversed(hit[1:]):
                    comps[i0][0].update(comps[i][0])
                    comps[i0][1].extend(comps[i][1])
                    del comps[i]
        components = [(sorted(ck), blks) for ck, blks in sorted(comps, key=lambda c: (len(c[0]), min(c[0])))]
        self._layers[L] = (out, keys, components)
        per = sum(-(-k[2] // _native.FileReads.ALIGN) * _native.FileReads.ALIGN + _native.FileReads.ALIGN for k in keys)
        if per > self._per:
            self._per = per
            self._bufs = [_aligned(self.BATCH * per) for _ in range(2)]
        return out, keys, components

    def _read(self, L: int, experts: list[int], buf: np.ndarray, files: Any = None) -> dict:
        """Read layer L's experts (distinct ids) into buf by ``files`` (None: ``files``): {(tensor key, e): its rows'
        bytes}."""
        A = _native.FileReads.ALIGN
        _, keys, _ = self._layer(L)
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

    @staticmethod
    def _build_blocks(blks: list[tuple], batch: list[tuple[int, int]], got: dict) -> list[tuple]:
        """Build ``pack_tiles`` block tuples for ``blks`` and ``batch`` from precomputed rebased rows."""
        blocks = []
        for head, col_stride, tail, t_spec, rel, row_of in blks:
            shared = len(row_of) == 1
            r0 = row_of[0] if shared else None
            for e, at in batch:
                tensors = [got[key, e].reshape(nr, nc) for key, nr, nc in t_spec]
                blocks.append((*head, at + rel, col_stride, tensors, r0 if shared else row_of[e], *tail))
        return blocks

    def _pack_stream(self, L: int, experts: list[tuple[int, int]], buf: np.ndarray, files: Any, kw: dict[str, Any]) -> None:
        """Read and pack a single decode-miss batch by streaming disjoint tensor components per adjacent-expert run."""
        A = _native.FileReads.ALIGN
        out_blks, _, components = self._layer(L)
        ordered = sorted(experts)
        runs: list[list[tuple[int, int]]] = []
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and ordered[j][0] == ordered[j - 1][0] + 1:
                j += 1
            runs.append(ordered[i:j])
            i = j
        if len(runs) * len(components) <= 1:
            got = self._read(L, [e for e, _ in ordered], buf, files)
            pack_tiles(self.pool.out, self._build_blocks(out_blks, ordered, got), **kw)
            return
        reads: list[tuple[int, int, int, int]] = []
        groups: list[int] = []
        group_specs: list[tuple[list[tuple[int, int]], list[tuple], dict[tuple[tuple[int, int, int], int], int]]] = []
        at = 0
        for run in runs:
            e0, e1 = run[0][0], run[-1][0]
            for comp_keys, comp_blks in components:
                gid = len(group_specs)
                offsets: dict[tuple[tuple[int, int, int], int], int] = {}
                for key in comp_keys:
                    f, off, per = key
                    lo = off + e0 * per
                    a = lo // A * A
                    n = -(-(off + e1 * per + per - a) // A) * A
                    reads.append((f, a, n, at))
                    groups.append(gid)
                    base = at + lo - a
                    for k, (e, _) in enumerate(run):
                        offsets[key, e] = base + k * per
                    at += n
                group_specs.append((run, comp_blks, offsets))
        assert at <= buf.size, (at, buf.size)
        r_arr = np.array(reads, np.int64).reshape(-1, 4)
        g_arr = np.array(groups, np.int32)
        with files.stream(buf, r_arr, g_arr) as stream:
            # Build block tuples while the background workers have already started issuing reads.
            group_blocks: list[list[tuple]] = []
            for run, comp_blks, offsets in group_specs:
                gblks: list[tuple] = []
                for head, col_stride, tail, t_spec, rel, row_of in comp_blks:
                    shared = len(row_of) == 1
                    r0 = row_of[0] if shared else None
                    for e, dst in run:
                        tensors = [buf[offsets[key, e]:offsets[key, e] + key[2]].reshape(nr, nc)
                                   for key, nr, nc in t_spec]
                        gblks.append((*head, dst + rel, col_stride, tensors, r0 if shared else row_of[e], *tail))
                group_blocks.append(gblks)
            while ready := stream.next():
                if len(ready) == 1:
                    pack_tiles(self.pool.out, group_blocks[ready[0]], **kw)
                else:
                    blocks: list[tuple] = []
                    for gid in ready:
                        blocks.extend(group_blocks[gid])
                    pack_tiles(self.pool.out, blocks, **kw)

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
        a decode step's misses, streamed by ``steps``)."""
        pool = self.pool
        batches = [experts[i:i + self.BATCH] for i in range(0, len(experts), self.BATCH)]
        want = [e for e, _ in batches[0]]
        if self._ahead is not None and self._ahead[0] == L and set(want) <= set(self._ahead[1]):
            job, views = self._ahead[2:]
        elif len(batches) == 1 and ahead is None:  # (a decode's misses: stream read and pack on this thread)
            if self._ahead is not None:
                self._ahead[2].result()
                self._ahead = None
            self._layer(L)  # (the buffers sized for its experts)
            buf = self._bufs[self._next]
            self._next ^= 1
            self._pack_stream(L, experts, buf, self.steps if step else self.files, kw)
            return
        else:
            if self._ahead is not None:
                self._ahead[2].result()
            job, views = self._start(L, want)
        self._ahead = None
        out_blks = self._layer(L)[0]
        for k, batch in enumerate(batches):
            job.result()
            got = views
            if k + 1 < len(batches):
                job, views = self._start(L, [e for e, _ in batches[k + 1]])
            elif ahead is not None and ahead[1]:
                job, views = self._start(*ahead)
                self._ahead = (ahead[0], tuple(ahead[1]), job, views)
            pack_tiles(pool.out, self._build_blocks(out_blks, batch, got), **kw)


def _aligned(n: int) -> np.ndarray:
    """n bytes at an address of a multiple of ``FileReads.ALIGN`` (a direct read's buffer)."""
    A = _native.FileReads.ALIGN
    b = np.empty(n + A, np.uint8)
    a = -b.ctypes.data % A
    return b[a:a + n]

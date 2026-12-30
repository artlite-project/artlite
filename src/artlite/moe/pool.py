"""An exact expert pool: an MoE model whose weight image has slots for C experts a layer, of E (``decode.image``'s
``pool``), and packs the others from the model file when a token routes to them. Every routed expert runs, from its
slot, so the outputs are the resident image's bit for bit; the image takes C / E of the experts' memory (Qwen4-35B-A3B
UD-IQ4_XS at 128 of 256 slots: 11.24 GB instead of 20.13).

The decode (``moe.mailbox``): after each MoE layer's routing the array waits, inside the step's one dispatch. The host
reads the routing's items in DDR (each column's experts), makes the experts resident (a missing one packed from the
file into a slot whose expert leaves), writes their slots' addresses into the layer's control packets and lets the
array go on (``_native.PoolMailbox``). A layer whose experts are all resident costs ~2 us on Strix Halo, a miss its
pack besides (~0.15 ms from the page cache).

Which expert leaves: the layers whose experts take the same bytes (all of UD-IQ4_XS's 40) share their slots, C a layer
(``_Slots``), and the expert of the lowest score leaves, whichever layer's: its uses, halved every 12 steps of its
layer (``DECAY``), kept also while no slot holds it. A layer whose tokens route to few experts so leaves slots to those
that need more. Replayed on the routings of ten conversations (chats, code, maths, documents), the steps miss 16% less
at 128 slots and 13% less at 64 than with an LRU over each layer's own C slots. An LRU over the shared slots misses 1%
more than the scores at 128 and 9% more at 64, S3-FIFO's queues as little at 128 and 2% more at 64.

The prefill (``moe.prefill``): a chunk's MoE layers are visited in its program's order, and the experts that the slots
do not hold pass through a ring of two layers' runs (the image's staging area). A worker thread packs visit k's E - C
non-resident experts into the ring's half k % 2 ahead (``chunk``: the first two visits, before the program starts;
``route``: visit k + 1, once visit k - 1's experts have run), all of them since a chunk's routing is known only at its
router and a chunk of 4096 tokens uses nearly every expert, in batches of ``STAGE_BATCH``: a batch that starts once the
visit's routing is known packs only the experts the chunk uses. A chunk of fewer than ``AHEAD_TOKENS`` valid tokens,
whose layers take a few ms and which uses few experts that the slots do not hold, packs each visit's at its routing,
only those it uses. The host waits for them only before the experts' GEMMs (``ready``), so that the packs run while the
NPU computes the layers before, or the layer's shared expert. Once a visit's experts have run (at the next visit's
routing, or after the program: ``finish``), its uses enter the scores and the slots that its layer holds take the
experts of the highest ones, copied from the ring (``_settle``): after a long chunk its most used, after a short one
often those the slots held before it. A pool never filled takes the lowest ids into its empty slots at its first visit
(a short chunk's: the experts it uses). The decode waits for the worker's last job before its first step (``settle``).
A group of chunks that the prefill runs layer-major (``GROUP_CHUNKS``, ``qwen35.prefill``'s "groups") routes each visit
once per chunk (``chunk``): its experts packed once for all of them, its slots settled by their counts' sum.

A long chunk's ring has runs for E - C experts a visit, so before it a layer that holds more than C gives slots back
(``_level``), and the visits of the others fill up to C. A short chunk leaves the layers what they hold: the decode
after a chat's next message goes on with the slots it had.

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
# visit's experts packed once per group, ``chunk``; Qwen4 in 16 GiB, its file read past the file cache: a 32K prompt
# 26.9 s instead of 32.4; groups of 4 another 1-2% faster, their copies of the carried buffers 4 slots, the decode 2%
# slower)
COLD_RATE = 2e9  # (bytes / s: experts packed slower than this came from the disk, ``_ask``; from the file cache Strix Halo
# packs one alone at 11e9, its SSD gives 1.3e9 page fault by page fault)
DECAY = 2 ** (-1 / 12)  # (a score halves in 12 steps: from 6 to 24 the misses change by 0.8% at 128 slots, by 5% at 64)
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


class _Slots:
    """The slots that ``layers`` share, whose experts take the same bytes: each slot's run in the image (``at``, a byte
    offset) and its expert (its layer's row times E plus its id, -1: empty); a row a layer, each expert's slot (-1: not
    resident) and its score, resident or not: its uses, each less by ``DECAY`` with every later step of the layer."""

    def __init__(self, layers: list[int], at: np.ndarray, E: int):
        self.layers, self.at = layers, at
        self.expert = np.full(len(at), -1, np.int64)
        self.slot = np.full((len(layers), E), -1, np.int64)
        self.score = np.zeros((len(layers), E))

    def drop(self, row: int, experts: np.ndarray) -> None:
        """The slots of a layer's ``experts`` (resident) are empty."""
        self.expert[self.slot[row, experts]] = -1
        self.slot[row, experts] = -1


class ExpertPool:
    """The slots of a pooled image (``image.pool`` C per MoE layer) in its buffer ``out`` (uint8; ``base``: its device
    address): which expert each slot holds, the packs. ``row``: a layer's group (``_Slots``, ``groups``) and its row there;
    ``slot``: that row of its slots."""

    def __init__(self, image: Any, gguf: GGUFFile, out: np.ndarray, base: int):
        """(how the experts are read: ``read_modes``)"""
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.C, self.E = image.pool, image.slabs[0].cols // 2
        self.layers = list(dict.fromkeys(r.layer for r in image.slabs))
        self.first = {L: next(r for r in image.slabs if r.layer == L) for L in self.layers}  # (a layer's slab base)
        self.groups = []
        for stride in dict.fromkeys(r.col_stride for r in self.first.values()):
            layers = [L for L in self.layers if self.first[L].col_stride == stride]
            at = np.array([[self.first[L].offset] for L in layers]) + 2 * stride * np.arange(self.C)
            self.groups.append(_Slots(layers, at.ravel(), self.E))
        self.row = {L: (g, i) for g in self.groups for i, L in enumerate(g.layers)}
        self.slot = {L: g.slot[i] for L, (g, i) in self.row.items()}
        self.missed = np.full((self.E + 1, 2), -1, np.int64)  # (a step's layer's misses: expert, slot; then a -1)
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
        self._tokens: tuple[int, ...] = ()  # (per routing of a visit its valid tokens)
        self._routed, self._cur = 0, 0  # (the visit's routings done; the visit routed last)
        self._sum = np.zeros(0, np.int64)  # (a group's visit: its routings' counts so far)
        self._pending: dict[int, _Visit] = {}
        self._worker: ThreadPoolExecutor | None = None
        self._last: Future | None = None
        self.modes = read_modes(image, gguf)  # (a prompt's experts, a step's or a short chunk's few)
        own = set(self.modes) - {MAPPED}
        self.reads = _Reads(self, own) if own else None

    def slot_at(self, L: int, s: int) -> int:
        """Slot s's run in the image (byte offset; the slots of layer L's group)."""
        return int(self.row[L][0].at[s])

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
        g, row = self.row[L]
        m = self.missed[:np.flatnonzero(self.missed[:, 0] < 0)[0]]
        g.drop(row, m[g.slot[row, m[:, 0]] == m[:, 1], 0])  # (none of another layer's)

    # ------------------------------------------------------------------
    # The prefill: a chunk's experts through the ring
    # ------------------------------------------------------------------

    def chunk(self, layers: list[int], *tokens: int) -> None:
        """A prefill chunk's MoE layers, in the order its program visits them (each once), for ``tokens`` valid tokens:
        its first two visits' experts packed ahead, or at a short chunk's routing (module docstring). Several
        ``tokens``: a group of long chunks run layer-major (``GROUP_CHUNKS``), each visit routed once per chunk, its
        experts packed once (all those the slots do not hold: their union is known at its last routing)."""
        assert len(layers) >= 2 and len(set(layers)) == len(layers), layers  # (visit k + 1 packed ahead of visit k's
        # settling: a layer's next visit at least two visits later)
        if self._visits:  # (a chunk that did not end: its packs and settling waited for, nothing of it kept)
            self.settle()
            self._pending.clear()
        self._visits, self._k, self._early = list(layers), 0, min(tokens) >= AHEAD_TOKENS
        assert len(tokens) == 1 or self._early, tokens
        self._tokens, self._routed = tokens, 0
        if self._early:
            self._level()
            for k in range(2):
                self._pack_visit(k)

    def route(self, L: int, counts: np.ndarray) -> np.ndarray:
        """Visit k's routing (layer L's experts used counts[e] times): its experts' runs (byte offsets in the image:
        each expert's slot, or its run in the ring's half k % 2), packed now in a short chunk; visit k - 1's experts have
        run (its piece ended before this visit's router), so its slots settle, and in a long chunk visit k + 1's experts
        are packed ahead into that half. A group's visit (``chunk``): its first routing does so, the counts add up to
        its last one's."""
        k = self._k
        assert self._visits and self._visits[k] == L, (L, self._visits, k)
        if not self._routed:
            if k not in self._pending:
                self._make_room(k, counts)
                self._pack_visit(k, counts)
            if k - 1 in self._pending:
                self._settle(k - 1)
            if self._early and k + 1 < len(self._visits) and k + 1 not in self._pending:
                self._pack_visit(k + 1)
        v = self._pending[k]
        self._routed += 1
        self._sum = counts if self._routed == 1 else self._sum + counts
        if self._routed == len(self._tokens):
            v.counts = self._sum
            self._k, self._routed = k + 1, 0
        self._cur = k
        return v.at

    def ready(self) -> None:
        """Before the experts' GEMMs of the visit routed last: its packs done (the host waits for them)."""
        t0 = time.perf_counter()
        if self._pending[self._cur].job.exception() is not None:
            self.settle()  # (raises it)
        self.wait_s += time.perf_counter() - t0

    def finish(self) -> None:
        """After a chunk's program: its last visit's slots settle (the worker's job: ``settle`` waits for it)."""
        assert self._k == len(self._visits), (self._k, self._visits)
        self._settle(self._k - 1)
        self._visits = []

    def settle(self) -> None:
        """Wait for the worker's jobs (before the decode's first step). Where one failed (a read of the file), those after
        it did not run: its error, and every slot is empty."""
        last, self._last = self._last, None
        if last is not None and last.exception() is not None:
            for g in self.groups:
                g.expert[:] = g.slot[:] = -1
            self._visits, self._pending = [], {}
            last.result()

    def _level(self) -> None:
        """Every layer in C slots at most, its experts of the lowest scores out of the others: a long chunk's visits stage
        all that the slots do not hold, for which the ring's halves have E - C runs (the slots left empty here fill up
        the layers that hold fewer, ``_pack_visit``)."""
        for g in self.groups:
            for row, slot in enumerate(g.slot):
                held = np.flatnonzero(slot >= 0)
                g.drop(row, held[np.argsort(g.score[row, held], kind="stable")[:max(len(held) - self.C, 0)]])

    def _make_room(self, k: int, counts: np.ndarray) -> None:
        """Before the packs of visit k of a short chunk, whose layer the decode may have left fewer than C slots: where
        the chunk uses more experts that no slot holds than the ring's half takes, the group's slots of the lowest scores
        become empty for the rest of them. (Rare: ``AHEAD_TOKENS``.)"""
        L = self._visits[k]
        (g, row), slot = self.row[L], self.slot[L]
        short = np.count_nonzero((counts > 0) & (slot < 0)) - (self.E - self.C) - np.count_nonzero(g.expert < 0)
        if short <= 0:
            return
        if k:  # (its copies into slots before the packs into slots that empty here)
            self._settle(k - 1)
        score = g.score.copy()
        score[row, counts > 0] = np.inf
        f = np.flatnonzero(g.expert >= 0)
        f = f[np.argsort(score.ravel()[g.expert[f]], kind="stable")[:short]]
        g.slot.ravel()[g.expert[f]] = -1
        g.expert[f] = -1

    def _pack_visit(self, k: int, counts: np.ndarray | None = None) -> None:
        """Visit k's experts that the slots do not hold, in id order (``counts``: its routing known, only those it uses):
        packed by the worker into empty slots, up to C of the layer's, the others into the ring's half k % 2, in batches of
        ``STAGE_BATCH`` while its routing is not known (``_stage``)."""
        L = self._visits[k]
        (g, row), slot = self.row[L], self.slot[L]
        out = np.flatnonzero(slot < 0 if counts is None else (slot < 0) & (counts > 0))
        empty = np.flatnonzero(g.expert < 0)[:min(len(out), max(self.C - np.count_nonzero(slot >= 0), 0))]
        fill, rest = out[:len(empty)], out[len(empty):]
        assert len(rest) <= self.E - self.C, (L, len(rest))
        g.expert[empty], slot[fill] = row * self.E + fill, empty
        if counts is None:
            self._asked[L][out] = False
        at = np.where(slot >= 0, g.at[slot], 0)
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
        """Visit k's experts have run: its n tokens enter the scores as n steps of one token that the experts' uses are
        spread over evenly, and the slots that the layer holds take its experts of the highest scores, of those resident
        and those used (ties: resident first, then the lower id), each new one copied by the worker from its run in the
        ring."""
        v = self._pending.pop(k)
        L, at, counts = v.L, v.at, v.counts
        assert counts is not None, k  # (its routing is known: ``route``)
        (g, row), slot, n = self.row[L], self.slot[L], sum(self._tokens)
        score, old = g.score[row], DECAY ** n
        score *= old
        score += counts * ((1 - old) / (1 - DECAY) / n)
        held = slot >= 0
        e = np.flatnonzero(held | (counts > 0))
        want = np.zeros(self.E, bool)
        want[e[np.lexsort((~held[e], -score[e]))][:np.count_nonzero(held)]] = True  # (stable: ties in id order)
        new, out = np.flatnonzero(want & ~held), np.flatnonzero(held & ~want)
        free = slot[out]
        g.drop(row, out)
        g.expert[free], slot[new] = row * self.E + new, free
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
        come from a hook on the CPU of the NPU's interrupts); its seconds into ``prefill_s``. A job after one that failed
        fails with its error (``settle``)."""
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, thread_name_prefix="expert-pool", initializer=portable.start_cpus)

        before = self._last

        def job() -> None:
            if before is not None:
                before.result()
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

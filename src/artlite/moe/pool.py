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
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from .. import _native, portable, settings
from ..decode.image import _pack_tiles
from ..decode.protocol import packed_slots
from ..gguf_model import GGUFFile, _hint
from ..operators.design import COLS
from . import route as MR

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
                 direct: bool | None = None, prefetch: int = 0):
        """(``direct``: the experts read past the page cache, ``_Reads``, a decode step's misses too; None:
        ``direct_reads``; ``prefetch``: K extra slots of each layer the lookahead prefetch owns: the last K of the
        layer's C slots, never demand's to evict (``Cuts``)"""
        assert image.pool > 0 and image.slabs, "an image of an expert pool"
        self.img, self.gguf, self.out, self.base = image, gguf, out, base
        self.C, self.E = image.pool, image.slabs[0].cols // 2
        self.prefetch_slots = max(0, int(prefetch))  # (the last K slots of each layer: the lookahead's, never demand's)
        self.demand_C = self.C - self.prefetch_slots  # (the demand's slots: C - K at least one)
        assert self.demand_C >= 1, (self.C, self.prefetch_slots)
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
        self._pages_lock = threading.Lock()
        self._tensors = {L: sorted({t for r in image.slabs if r.layer == L for b in r.blocks for t in b.tensors})
                         for L in self.layers}
        # (the decode's expert uses, those missed, its packs' seconds; the prefill's experts packed into the ring, into
        # slots, the worker's seconds, the host's waits for it)
        self.uses = self.misses = self.staged = self.slotted = 0
        self.decode_s = self.prefill_s = self.wait_s = 0.0
        self.prefetched = self.prefetch_misses = 0  # (the decode's lookahead: experts predicted, misses packed)
        self.prefetch_s = 0.0
        self.prefetch_reused = 0  # (predicted experts that a demand found resident)
        self.prefetch_hits = 0  # (predicted experts actually packed by prefetch and later used by demand)
        self.prefetch_skipped = 0  # (``MOE_PREFETCH_DECOUPLE``: a not-yet-packing prefetch job dropped at a cut)
        self._pf_packed: dict[int, set[int]] = {}
        self.momentum_applied = 0  # (lookahead predictions with a logit-residual momentum term)
        self.wn_experts = self.wn_ranges = self.wn_bytes = 0  # (the lookahead's MADV_WILLNEED hints)
        self.wn_s = 0.0
        self.prewarmed = 0
        self.prewarm_pinned: set[int] = set()  # (layers whose prewarmed hot set stays pinned through prefill settle)
        self.cut_wait_pf_s = 0.0  # (``Cuts._wait``: seconds and counts, the prediction / prefetch-job futures waited for)
        self.cut_wait_pf_n = 0
        self.cut_wait_job_s = 0.0
        self.cut_wait_job_n = 0
        self.cut_pred_n = 0  # (prediction jobs submitted)
        self.cut_pred_work_s = 0.0  # (their worker time)
        self.cut_pred_queue_s = 0.0  # (the worker's start after the submit)
        self.cut_xread_s = 0.0  # (the router input read on the cut thread)
        self.demand_wait_s = 0.0  # (a prefetch job's wait for the demand's pack: ``_demand_active``)
        self._demand_cond = threading.Condition()
        self._demand_active = 0
        self._demand_waits = 0
        self._pf_state: dict[int, str] = {}  # (a prefetch job's phase per layer: packing; the cancel/start handshake)
        self._pf_state_lock = threading.Lock()
        self._parts_cache: dict[int, list] = {}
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
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        kw = {"threads": self.threads, "item_rows": PACK_ROWS} if few else {}
        if self.reads is not None:
            self.reads.pack(L, experts, ahead, step=step, **kw)
            return time.perf_counter() - t0
        _pack_tiles(self.out, self.img.place(self._blocks[L], experts), **kw)
        with self._pages_lock:
            self._mapped.add(L)
        if release:
            self.release()
        return time.perf_counter() - t0

    def release(self) -> None:
        """Give the file's pages that packs read back (whole tensors: the page faults map the pages around an
        expert's too)."""
        with self._pages_lock:
            mapped, self._mapped = self._mapped, set()
        for L in mapped:
            for name in self._tensors[L]:
                self.gguf.release(name)

    # ------------------------------------------------------------------
    # The decode's lookahead prefetch (the host side, ``Cuts``)
    # ------------------------------------------------------------------

    def _hint_parts(self, L: int, blocks: list[tuple]) -> list[tuple[tuple[str, ...], list[np.ndarray], np.ndarray]]:
        """``expert_blocks``' parts for the hint: per part its tensor names, the packer's raw rows (``x[10]``) and its
        ``x[11]`` rows (2 E, n: the halves' rows in the part's tensor stack, -1 padding)."""
        if L not in self._parts_cache:
            out, xs = [], iter(blocks)
            for r in self.img.slabs:
                if r.layer != L:
                    continue
                for b in r.blocks:
                    ps = (b.parts(self.img.tensor(b.tensors[0]).rows) if hasattr(b, "parts")
                          else [(None, 0, 0, b.tensors, None)])
                    for _fmt, _R, _rt, names, _rows in ps:
                        _, x = next(xs)
                        assert len(names) == len(x[10]), (r.name, names, len(x[10]))
                        out.append((tuple(names), x[10], np.asarray(x[11], np.int64)))
            self._parts_cache[L] = out
        return self._parts_cache[L]

    def willneed(self, L: int, experts: np.ndarray) -> float:
        """Ask the kernel to read into the file cache, now, the pages of layer L's ``experts`` rows (MADV_WILLNEED: per
        tensor, the experts' rows coalesced into contiguous runs); returns its seconds. The hint only reads ahead: the
        pack's reads, the slots and the counters are as without it."""
        ids = np.unique(np.asarray(experts, np.int64))
        if ids.size == 0:
            return 0.0
        t0 = time.perf_counter()
        if L not in self._blocks:
            self._blocks[L] = self.img.expert_blocks(L)
        runs: list[tuple[np.ndarray, int, int]] = []  # (file mapping, file offset, bytes); adjacent ranges merged
        ix = (2 * ids[:, None] + np.arange(2)).ravel()
        for names, raws, rows in self._hint_parts(L, self._blocks[L]):
            sel = rows[ix]
            sel = sel[sel >= 0]
            if sel.size == 0:
                continue
            if len(names) > 1:
                cuts = np.cumsum([0, *(raw.shape[0] for raw in raws)])
                parts = [(n, raw, int(k0), int(k1)) for n, raw, k0, k1 in zip(names, raws, cuts[:-1], cuts[1:])]
            else:
                parts = [(names[0], raws[0], 0, int(raws[0].shape[0]))]
            for name, raw, k0, k1 in parts:
                rsel = sel[(sel >= k0) & (sel < k1)]
                if rsel.size == 0:
                    continue
                rsel = np.sort(rsel) - k0
                rsel = rsel[np.r_[True, rsel[1:] != rsel[:-1]]] if rsel.size > 1 else rsel
                m = self.gguf._mapped(name)
                if m is None:
                    continue
                data, off, size = m
                stride, width = int(raw.strides[0]), int(raw.shape[1])
                d = np.flatnonzero(np.diff(rsel) != 1)
                starts, ends = rsel[np.r_[0, d + 1]], rsel[np.r_[d, rsel.size - 1]] + 1
                a = starts * stride + off
                b = (ends - 1) * stride + width + off
                ok = b <= off + size
                for lo, hi in zip(a[ok].tolist(), b[ok].tolist(), strict=True):
                    n = hi - lo
                    if runs and runs[-1][0] is data and runs[-1][1] + runs[-1][2] == lo:
                        runs[-1] = (data, runs[-1][1], runs[-1][2] + n)
                    else:
                        runs.append((data, lo, n))
        for data, lo, nbytes in runs:
            _hint(data, "willneed", lo, nbytes)
        self.wn_experts += len(ids)
        self.wn_ranges += len(runs)
        self.wn_bytes += sum(n for _, _, n in runs)
        self.wn_s += time.perf_counter() - t0
        return self.wn_s

    def prefetch(self, L: int, experts: np.ndarray, cancel: Any = None) -> float:
        """Pack layer L's predicted experts (distinct ids) into its slots, as ``serve`` does for the demand but without
        counting as a use; a later demand that finds them resident does not pack them again. With ``prefetch_slots``
        K > 0 the predicted experts go only into the layer's K extra slots (C-K .. C-1), so a lookahead never evicts a
        demand expert; the demand's ``serve`` sees them as residents. ``cancel`` (``MOE_PREFETCH_DECOUPLE``): a
        ``threading.Event``; a job still waiting for the demand's pack can be dropped before it changes the slot table."""
        if len(experts) == 0 or (cancel is not None and cancel.is_set()):
            return 0.0
        if self._demand_active:  # (MobiInfer demand priority: background prefetch waits for the demand's pack)
            t_w = time.perf_counter()
            with self._demand_cond:
                self._demand_waits += 1
                while self._demand_active and not (cancel is not None and cancel.is_set()):
                    self._demand_cond.wait()
                if cancel is not None and cancel.is_set():
                    return 0.0
            self.demand_wait_s += time.perf_counter() - t_w
        if cancel is not None:
            with self._pf_state_lock:
                if cancel.is_set():
                    return 0.0
                self._pf_state[L] = "packing"
        experts = np.sort(np.asarray(experts, np.int64))  # (ascending: a layer's rows of a tensor read in file order)
        t0 = time.perf_counter()
        self.clock += 1
        if self.prefetch_slots > 0:
            slot, expert, last = self.slot[L], self.expert[L], self.last[L]
            C = self.demand_C
            K = self.C - C
            ids = np.unique(experts)
            ids = ids[(ids >= 0) & (ids < self.E)]
            miss: list[tuple[int, int]] = []
            for e in ids:
                e = int(e)
                if slot[e] >= 0:
                    continue
                rel = np.arange(C, C + K, dtype=np.int64)
                empty = rel[expert[rel] < 0]
                if empty.size:
                    j = int(empty[0])
                else:
                    j = int(rel[np.argmin(last[rel])])
                old = int(expert[j])
                if old >= 0:
                    slot[old] = -1
                slot[e], expert[j], last[j] = j, e, self.clock
                miss.append((e, j))
            self.prefetched += len(ids)
            if miss:
                self.prefetch_misses += len(miss)
                self._pf_packed.setdefault(L, set()).update(int(e) for e, _ in miss)
                self.prefetch_s += self.pack(L, [(e, self.slot_at(L, s)) for e, s in miss], release=False)
            return time.perf_counter() - t0
        miss = np.empty((self.C, 2), np.int64)  # (a local buffer: ``serve``'s is the demand's)
        m = _native.moe_pool_serve(np.ascontiguousarray(experts, np.int64), self.slot[L], self.expert[L], self.last[L],
                                   self.clock, miss)
        self.prefetched += len(experts)
        if m:
            self.prefetch_misses += m
            self._pf_packed.setdefault(L, set()).update(int(e) for e, _ in miss[:m])
            self.prefetch_s += self.pack(L, [(int(e), self.slot_at(L, int(s))) for e, s in miss[:m]], release=False)
        return time.perf_counter() - t0

    def submit_prefetch(self, L: int, experts: np.ndarray, cancel: Any = None) -> Future:
        """A prefetch job on the pool's worker (``settle`` waits for it)."""
        return self._submit(self.prefetch, L, experts, cancel)

    def prewarm(self, orders: dict[int, list[int]]) -> None:
        """Fill layer L's slots with its hot experts (a ranked list: ``--moe-prewarm``), packing them at load; the
        earlier an expert, the more recent its slot's LRU clock."""
        t0 = time.perf_counter()
        for L, ids in orders.items():
            if L not in self.first:
                continue
            seen: list[int] = []
            for e in ids:
                e = int(e)
                if 0 <= e < self.E and e not in seen:
                    seen.append(e)
            if not seen:
                continue
            n = min(len(seen), self.demand_C)
            self.slot[L][:] = -1
            self.expert[L][:] = -1
            self.expert[L][:n] = seen[:n]
            self.slot[L][seen[:n]] = np.arange(n, dtype=np.int64)
            self.clock += n
            self.last[L][:n] = self.clock - np.arange(n, dtype=np.int64)
            self.last[L][n:] = 0
            self.pack(L, [(e, self.slot_at(L, s)) for s, e in enumerate(seen[:n])], release=False)
            self.prewarmed += n
            self.prewarm_pinned.add(L)
        self.prefill_s += time.perf_counter() - t0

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
            with self._demand_cond:
                self._demand_active += 1
                self._demand_cond.notify_all()
            try:
                self.decode_s += self.pack(L, [(int(e), self.slot_at(L, int(f))) for e, f in self.missed[:m]],
                                           release=False, step=True)
            finally:
                with self._demand_cond:
                    self._demand_active -= 1
                    self._demand_cond.notify_all()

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
        if L in self.prewarm_pinned:  # (a prewarmed hot set stays pinned through prefill; the ring serves the misses)
            return
        slot, expert, last = self.slot[L], self.expert[L], self.last[L]
        used = np.flatnonzero(counts > 0)
        C = self.demand_C if self.prefetch_slots > 0 else len(expert)
        want = used[np.lexsort((slot[used] < 0, -counts[used]))][:C]  # (stable: equal keys keep the id order)
        new = want[slot[want] < 0]
        cand = np.flatnonzero(~np.isin(expert[:C], want))  # (demand slots of no wanted expert: empty, then least recent)
        if len(cand) < len(new):
            cand = np.concatenate([cand, np.arange(C, len(expert), dtype=np.int64)])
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
        if self.prefetched:
            out += (f"; lookahead {self.prefetched} predicted, {self.prefetch_misses} packed, "
                    f"{self.prefetch_reused} reused by demand, {self.prefetch_hits} packed hits in "
                    f"{self.prefetch_s:.2f} s")
        if self.momentum_applied:
            out += f"; momentum {self.momentum_applied} lookahead residuals"
        if self._demand_waits:
            out += f"; demand-priority waits {self._demand_waits}"
        if self.cut_wait_pf_n or self.cut_wait_job_n:
            out += (f"; cut waits: prediction {self.cut_wait_pf_n} x "
                    f"{self.cut_wait_pf_s / max(1, self.cut_wait_pf_n) * 1e3:.3f} ms ({self.cut_wait_pf_s:.2f} s), "
                    f"prefetch job {self.cut_wait_job_n} x {self.cut_wait_job_s / max(1, self.cut_wait_job_n) * 1e3:.3f} ms "
                    f"({self.cut_wait_job_s:.2f} s)")
        if self.cut_pred_n:
            out += (f", pred jobs {self.cut_pred_n}: worker {self.cut_pred_work_s:.2f} s, queue "
                    f"{self.cut_pred_queue_s:.2f} s, xread {self.cut_xread_s:.2f} s")
        if self.demand_wait_s:
            out += f", prefetch demand-wait {self.demand_wait_s:.2f} s"
        if self.wn_experts:
            out += (f"; willneed {self.wn_experts} experts in {self.wn_ranges} ranges "
                    f"({self.wn_bytes / 1e6:.1f} MB) in {self.wn_s:.2f} s")
        if self.prefetch_skipped:
            out += f"; prefetch skipped {self.prefetch_skipped}"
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
                 moe_in: dict[int, tuple[int, int]] | None = None, packed: bool = False, prefetch: int = 0,
                 horizon: int = 1, trace: str | None = None, willneed: bool = False):
        self.pool, self.dev = pool, dev
        self._slots = slots
        self.moe_in = moe_in or {}
        self.packed = packed
        self.prefetch = prefetch
        self.horizon = horizon
        self.willneed = willneed  # (MADV_WILLNEED the predicted experts' rows into the file cache before the pack)
        self._pf_ema_hit = 0.5  # (adaptive lookahead: per-layer demand hit-rate EMA; prefetch only on low hit/early steps)
        self._pf_steps = 0
        self._pf_paused = False
        self._pf_off_full_sidecar = False
        self.S = 1
        self._trace_path = trace
        self._predicted_ids: dict[int, np.ndarray] = {}
        self._pred_z: dict[int, np.ndarray] = {}  # (raw predicted router logits of the last lookahead per layer)
        self.tokens: list[int] = []  # (the step's tokens: the L0 LUT key)
        self._l0_lut: dict[int, tuple[int, np.ndarray]] = {}  # (direct-mapped 4096-entry token->L0 top8 LUT)
        self._l0_layer: int | None = None
        self._residual: dict[int, np.ndarray] = {}  # (z_true - z_pred of the previous step; MobiInfer momentum)
        self._jobs: dict[int, Future] = {}
        self._pf_exec: ThreadPoolExecutor | None = None  # (lookahead prediction/read on its own thread)
        self._pf_fut: dict[int, Future] = {}
        self._pf_cancel: dict[int, Any] = {}  # (the per-target cancellation events of the decoupled prefetch)
        self._router_w: dict[int, np.ndarray] = {}
        self._prefetch_error: str | None = None
        self._les_diag = False
        self._events: list[tuple[str, int]] = []
        self._pred_begin_s = 0.0
        self._pred_submit_s = 0.0
        self._pred_read_s = 0.0
        self._pred_work_s = 0.0
        self._wait_pf_s = 0.0
        self._wait_np = 0
        self._wait_job_s = 0.0
        self._wait_nj = 0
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
        """Before a step: the prefill's last jobs done (``ExpertPool.settle``), the lookahead's drained, every
        layer's probe words zeroed in DDR; the L0 LUT prefetches the step's tokens' layer 0 experts."""
        self._drain()
        self.pool.settle()
        if self.words is not None:
            self.words[self.zero] = 0
            self.dev.flush_lines("ACT", self.zero * 4)
        if self.prefetch > 0 and self.tokens and self.layers and self._l0_lut:
            L0 = self.layers[0]
            hits = []
            for t in self.tokens:
                e = self._l0_lut.get(((int(t) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095)
                if e is not None and e[0] == int(t):
                    hits.append(e[1])
            ids = np.unique(np.concatenate(hits)) if hits else np.empty(0, np.int64)
            if ids.size:
                self._predicted_ids[L0] = ids.astype(np.int64)
                if L0 not in self._jobs:
                    self._jobs[L0] = self.pool.submit_prefetch(L0, ids.astype(np.int64))

    def cut(self, k: int) -> None:
        """At cut k: layer ``layers[k]``'s packets once in DDR (polled), their experts resident, their addresses
        rewritten (and flushed); then the lookahead prediction of the next layer starts while the demand's misses
        pack."""
        self._events.append(("cut", self.layers[k]))
        L, pool = self.layers[k], self.pool
        self._wait(L)
        pool.release()  # (the last cut's packs: the NPU runs the layer meanwhile)
        pool.clock += 1
        try:
            m, n = _native.moe_pool_cut(self.words, self.probe[L], self.len_w[L], self.base[L], pool.stride(L),
                                        pool.slot[L], pool.expert[L], pool.last[L], pool.clock, pool.missed, POLL_S)
        except _native.Error as e:  # (never pushed: an address outside the image would fault or hang the dispatch)
            raise RuntimeError(f"layer {L}: {e}") from None
        self._schedule_prefetch(k)  # (start the prediction while the demand's misses pack)
        pool.served(L, n, m)
        # (adaptive lookahead: stop prefetching when the slots already hold the step's experts; resume on misses)
        hit = 1.0 - m / max(n, 1)
        self._pf_ema_hit = 0.8 * self._pf_ema_hit + 0.2 * hit
        self._pf_steps += 1
        if self._pf_steps >= 3:
            if self._pf_ema_hit >= 0.90:
                self._pf_paused = True
            elif self._pf_ema_hit < 0.80:
                self._pf_paused = False
        used = pool.expert[L][pool.last[L] == pool.clock]  # (the experts this cut served: the slots at its clock)
        if self.layers and L == self.layers[0] and self.tokens:
            # (MobiInfer L0 LUT: token -> the token's L0 top-8 experts from its router logits, not the union of slots)
            l0 = None
            try:
                w0, x0 = self._weight(L), self._read_x(L)
                if w0 is not None and x0 is not None and x0.shape[0] == len(self.tokens):
                    k0 = min(8, w0.shape[0])
                    part = np.argpartition(-(x0 @ w0.T), k0 - 1, axis=1)[:, :k0]
                    l0 = part
            except (AttributeError, KeyError, ValueError, TypeError):
                l0 = None
            for i, tok in enumerate(self.tokens):
                idx = ((int(tok) * 2654435761) & 0xFFFFFFFF) >> 20 & 4095
                self._l0_lut[idx] = (int(tok), np.asarray(l0[i], np.int64).copy() if l0 is not None
                                     else np.asarray(used, np.int64).copy())
        if (packed := pool._pf_packed.pop(L, None)) is not None and packed:
            pool.prefetch_hits += len(packed & {int(e) for e in used})
        if (pred := self._predicted_ids.pop(L, None)) is not None and pred.size:
            pool.prefetch_reused += int(np.isin(used, pred).sum())
        if self._trace_path:
            # (an append per cut, closed at once: the trace is small and the file's descriptor stays clean)
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"layer": L, "experts": [used.tolist()]}) + "\n")

    def _wait(self, L: int) -> None:
        """Wait for the prefetch job of layer L (another layer's runs on meanwhile)."""
        pf = self._pf_fut.pop(L, None)
        if pf is not None:  # (its prediction submits the prefetch job, so wait it first)
            t0 = time.perf_counter()
            try:
                pf.result()
            except (OSError, RuntimeError, ValueError, _native.Error) as e:  # (prediction is a hint)
                self._prefetch_error = f"{type(e).__name__}: {e}"
            dt = time.perf_counter() - t0
            self._wait_pf_s += dt
            self._wait_np += 1
            self.pool.cut_wait_pf_s += dt
            self.pool.cut_wait_pf_n += 1
        fut = self._jobs.pop(L, None)
        if fut is not None:
            t0 = time.perf_counter()
            skipped = False
            ev = self._pf_cancel.pop(L, None)
            if settings.MOE_PREFETCH_DECOUPLE.get() and not fut.done():
                # (a job still waiting for the demand's pack has not touched the slot table: drop it; one that is
                # already packing must be waited for. The state lock orders this cancel with ``prefetch``'s check.)
                with self.pool._pf_state_lock:
                    packing = self.pool._pf_state.get(L) == "packing"
                    if not packing and ev is not None:
                        ev.set()
                        fut.cancel()
                        skipped = True
                        self.pool._pf_state.pop(L, None)
            if skipped:
                with self.pool._pf_state_lock:
                    self.pool._pf_state.pop(L, None)
                self.pool.prefetch_skipped += 1
            else:
                try:
                    fut.result()
                except (OSError, RuntimeError, ValueError, _native.Error) as e:  # (prefetch is a hint: demand serves again)
                    self._prefetch_error = f"{type(e).__name__}: {e}"
                with self.pool._pf_state_lock:
                    self.pool._pf_state.pop(L, None)
            dt = time.perf_counter() - t0
            self._wait_job_s += dt
            self._wait_nj += 1
            self.pool.cut_wait_job_s += dt
            self.pool.cut_wait_job_n += 1

    def _drain(self) -> None:
        for L in tuple(self._pf_fut):
            self._wait(L)
        for L in tuple(self._jobs):
            self._wait(L)

    def _read_x(self, L: int) -> np.ndarray | None:
        """The layer's router input x (S, K) in fp32 from its ``moe_in`` input region, or None (no prefetch data)."""
        if L not in self.moe_in:
            return None
        off, K = self.moe_in[L]
        S = max(1, min(self.S, self._slots))
        sp = packed_slots(S) if self.packed else self._slots
        nbytes = 2 * sp * K
        self.dev.fetch("ACT", off, nbytes)
        raw = self.dev.view("ACT")[off:off + nbytes].view(np.uint16).reshape(K // 8, sp, 8)[:, :S, :]
        rows = np.ascontiguousarray(raw.transpose(1, 0, 2)).reshape(S, K).view(bfloat16).astype(np.float32)
        return rows

    def _weight(self, L: int) -> np.ndarray | None:
        """The layer's router weights (E, H) fp32, raw for hyper-connections (the router's planes as the file's) or
        scaled by the FFN norm's ratio for the other MoE models (``moe.image``'s ``scaled_planes``)."""
        if L in self._router_w:
            return self._router_w[L]
        g = self.pool.gguf
        try:
            t = g.tensor(f"blk.{L}.ffn_gate_inp.weight")
        except KeyError:
            return None
        w = np.asarray(t.dequantize(), np.float32).reshape(t.rows, t.cols)
        cfg = getattr(self.pool.img, "cfg", None)
        if cfg is not None and not getattr(cfg, "hc", False):
            n = np.asarray(g.tensor(f"blk.{L}.post_attention_norm.weight").dequantize(), np.float32).reshape(-1)
            nb = n.astype(bfloat16).astype(np.float32)
            w = w * np.where(nb != 0, n / np.where(nb != 0, nb, 1), 1).astype(np.float32)[None, :]
        self._router_w[L] = w
        return w

    @staticmethod
    def _predicted(logits: np.ndarray, depth: int) -> list[int]:
        """Top-depth experts (by votes over the slots, then their best logit) of predicted logits (S, E)."""
        k = min(depth, logits.shape[1])
        if k <= 0:
            return []
        part = np.argpartition(-logits, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(logits, part, axis=1)
        flat, fvals = part.ravel(), vals.ravel()
        uniq, inv = np.unique(flat, return_inverse=True)
        votes = np.bincount(inv).astype(np.float32)
        best = np.full(len(uniq), -np.inf, np.float32)
        np.maximum.at(best, inv, fvals)
        order = np.lexsort((-best, -votes))
        return uniq[order][:k].tolist()

    def _schedule_prefetch(self, k: int) -> None:
        """Queue the lookahead prediction on its own thread. Read the layer's router input x here (the NPU's next part
        may overwrite the ACT region; the x copy is safe for the worker), then let the worker do the matmul/prediction
        and submit the prefetch job; the next cut waits in ``_wait``."""
        if self.prefetch <= 0 or not self.moe_in or self._pf_paused or self._pf_off_full_sidecar:
            return
        if not self.layers:
            return
        i = k % len(self.layers)
        L_next = self.layers[(i + 1) % len(self.layers)]
        if L_next in self._pf_fut:
            return
        t0 = time.perf_counter()
        x = self._read_x(self.layers[i])
        if x is None:
            return
        rd = time.perf_counter() - t0
        self._pred_read_s += rd
        self.pool.cut_xread_s += rd
        if self._pf_exec is None:
            self._pf_exec = ThreadPoolExecutor(1, thread_name_prefix="moe-prefetch-pred", initializer=portable.start_cpus)
        self._pred_submit_s = time.perf_counter()
        self.pool.cut_pred_n += 1
        self._pf_fut[L_next] = self._pf_exec.submit(self._start_prefetch, i, x)

    def _start_prefetch(self, k: int, x: np.ndarray | None = None) -> None:
        """Predict the next MoE layer's experts from this layer's router input x and the next layer's router weights,
        and pack them on the pool's worker while the NPU runs the next part."""
        if self.prefetch <= 0 or not self.moe_in or self._pf_paused or self._pf_off_full_sidecar:
            return
        L = self.layers[k]
        i = self.layers.index(L)
        targets = self.layers[i + 1:i + 1 + self.horizon]
        self._pred_begin_s = time.perf_counter()
        self.pool.cut_pred_queue_s += self._pred_begin_s - self._pred_submit_s
        if not targets:
            return
        if x is None:
            x = self._read_x(L)
        if x is None:
            return
        # (logit-residual momentum, MobiInfer's lookahead: z_adj = z_pred + gamma * (z_true(t-1) - z_pred(t-1));
        # here z_true is the current layer's router logits computed from its MoE input x and router weights)
        try:
            wl = self._weight(L)  # (cached after the first step; never a pack, only the router weight)
        except (AttributeError, KeyError, ValueError, TypeError):
            wl = None
        if wl is not None:
            z_true = x @ wl.T
            zp = self._pred_z.get(L)
            if zp is not None and zp.shape == z_true.shape:
                self._residual[L] = (z_true - zp).astype(np.float32)
        for t in targets:
            if t in self._jobs:
                continue
            w = self._weight(t)
            if w is None:
                continue
            raw = x @ w.T
            self._pred_z[t] = raw
            logits = raw
            res = self._residual.get(t)
            if res is not None and res.shape == raw.shape:
                logits = raw + 0.5 * res  # (gamma: half, between GDN 0.5 and full-attn 0.75)
                self.pool.momentum_applied += 1
            ids = self._predicted(logits, self.prefetch)
            if not ids:
                continue
            arr = np.asarray(ids, np.int64)
            self._predicted_ids[t] = arr
            if self.willneed:  # (the hint first: the pack's page faults then find the rows cached or in flight; sync)
                try:
                    self.pool.willneed(t, arr)
                except (OSError, RuntimeError, ValueError, _native.Error):
                    pass  # (a hint: a failure does not stop the demand, as ``_wait``'s)
            ev = threading.Event() if settings.MOE_PREFETCH_DECOUPLE.get() else None
            self._jobs[t] = self.pool.submit_prefetch(t, arr, ev)
            if ev is not None:
                self._pf_cancel[t] = ev
        wk = time.perf_counter() - self._pred_begin_s
        self._pred_work_s += wk
        self.pool.cut_pred_work_s += wk

    def warm_router(self) -> None:
        """Dequantise every MoE layer's router weights now (the load/prefill, not the first decode step's cut): the
        first lookahead prediction would otherwise pay the GGUF dequant in its worker (~2 ms a layer)."""
        if self.prefetch <= 0:
            return
        for L in self.layers:
            try:
                self._weight(L)
            except (KeyError, AttributeError, ValueError, TypeError):
                pass

    def close(self) -> None:
        """The lookahead prediction executor given back."""
        if self._pf_exec is not None:
            self._pf_exec.shutdown(wait=True)
            self._pf_exec = None


# the header words of a control task's writes (``route.packet_words``: per BD two writes of a stream header and a
# control header, then the push's and the lock's)
_HEADERS = tuple(sorted({12 * i + j for i in range(MR.MAX_ITEMS) for j in (0, 1, 6, 7)} | {60, 61, 63, 64}))
assert max(_HEADERS) < MR.PACKET_WORDS

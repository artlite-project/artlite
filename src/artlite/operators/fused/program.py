"""Programs assembled on the host from a library ELF's control program (``Library``; no device here).

A library's control program (``array.sequence.main_program``) has one block per entry: a ConfigureOp (an expanded PDI
load: the array reset and its design's configuration, ending with the cores' enables) and a RunOp (the entry's runtime
sequence). A program lists items, each an entry with the
device addresses of its arguments; ``Assembler.assemble`` writes the items' RunOps with those addresses, an entry's
configuration only where the previous item is of another design:

- the configurations' PDI loads alternate between the library's two (the firmware skips the load, and with it the
  array reset, of the PDI it loaded last); a piece's first loads the other one first (skipped after the previous
  piece: 0.25 us), so that its own load resets whatever ran before (a piece assembled and never dispatched, one a
  TDR stopped, another context's, a fresh context: neither PDI loaded yet);
- a RunOp right after another of its design: the form with a poll for a free task-queue slot before each shim task
  push, without the writes of the scratchpad parameters that the cores still hold (``Run.again``);
- memory-tile BDs the registers already hold since the last configuration left out (``Run.emit``), and the shim
  channels' controller ids the program wrote since the last array reset (``Run.controller_ids``);
- each configuration without its writes of values the stream switch ports, slots, shim mux and shim BDs hold after the
  previous configuration and its design's RunOps (``trim``, cached per pair of entries: ``Assembler._trim``; Qwen3.5
  9B's 256-token chunk 176.2 -> 174.0 ms);
- the configurations without the writes their PDI load's array reset makes redundant, a tile's stream switch ports
  as blockwrites (``prune``: 57% fewer configuration operations in a Llama prefill chunk, -6% time at 1K tokens);
- the cores' program and data memory by control packets where they cost less than blockwrites (``ctrlpkt``: a Llama
  1B chunk of 128 tokens 43 -> 35 ms), from a packet buffer the library allocates (``Assembler.place``);
- a configuration after another of the same piece without the array reset (``Quiet``: the PDI loaded last again, which
  the firmware skips, 0.25 against 37 us; a 64-token chunk of Qwen3 0.6B or qwen35 0.8B -7 to -8 ms): the previous
  design's cores outside the next one held in reset, its cores that wait on a neighbour's locks too and those locks
  flushed (``locks``), each tile of the design quiesced by its packets (``ctrlpkt.Loader(reused=True)``). The reset
  stays where a design could still disturb the next one (``Assembler._quiet``: a stale stream switch master on a slave
  the next design uses, a memory tile DMA of either one on a neighbour's locks, a channel of the next one that
  sends before any lock release) and at a piece's first configuration (another context may have run before it). It
  is built on the control packets: none without them (``ctrlpkt.PACKETS``).
"""

from __future__ import annotations

import dataclasses
import itertools
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ... import txn
from ...npu_regs import CORE_CONTROL_RESET, CORE_TILE, MEM_TILE, tile_map
from . import ctrlpkt, quiet, repeat, trim
from .bdelide import Run, host_params
from .elf import ShimBd
from .prune import prune

if TYPE_CHECKING:
    from ..neighbour_locks import Census

# Bytes of a program's piece (a dispatch: ``Library.run``) at most: the process's two piece BOs share its device heap
# with the PDIs (smaller on a heap that cannot grow: ``library.Pieces``)
PIECE_BYTES = 24 << 20
_CORE_CONTROL = CORE_TILE.control[0]
_MEM_BD_WORDS = (MEM_TILE.bds[1] - MEM_TILE.bds[0]) // 4


Item = tuple[int, Sequence[int]]  # (entry, the device addresses of its arguments)
Slot = tuple[int, int, int, int]  # (scratch start, end, entry, argument): where the ELF placed an entry's argument


@dataclass(eq=False)
class Block:
    """An entry of the library: its configuration (words 0 .. 3: room for a PDI load, ``Assembler.assemble``'s),
    operation count and RunOp, the argument of each data BD and its byte offset in it. ``design``: the first entry with
    the same configuration and packets (operators that share one array design and differ in their runtime sequences;
    designs that differ only in program memory differ only in their packets). ``packets``: the control packets of its
    program memory (``ctrlpkt``) and the configuration word of each one's shim BD address (``Assembler.place``). Entries
    that have the same configuration in the ELF share its arrays (``_Configuration``). A RunOp with repeat regions
    (``repeat``) holds none of them; ``Assembler.variant`` puts them in."""

    config: np.ndarray
    n_config: int
    run: Run
    bd_arg: np.ndarray
    bd_rel: np.ndarray
    design: int
    packets: list[tuple[int, np.ndarray]] = field(default_factory=list)
    ports: dict[int, dict[int, int]] = field(default_factory=dict)  # (``quiet.ports`` of its configuration)
    quiet: quiet.Quiet | None = None
    entry: int = 0  # (the runlist entry: a variant's, ``Assembler.variant``)
    regions: repeat.Regions | None = None  # (its RunOp's repeat regions; ``run`` has none of them)


class _Configuration(NamedTuple):
    """A configuration as the ``Block`` of every entry that has it holds it (``Block``'s fields), and the bytes that
    tell its design from others (``key``)."""

    config: np.ndarray
    n_config: int
    packets: list[tuple[int, np.ndarray]]
    ports: dict[int, dict[int, int]]
    quiet: quiet.Quiet | None
    key: bytes


def _configuration(cfg: np.ndarray) -> _Configuration:
    """An entry's configuration in the ELF, ``cfg`` (after its PDI load), as its ``Block`` holds it: pruned, its tiles'
    writes as control packets where they cost less so, and its form without the array reset."""
    loader = moved = None  # (moved: the loader of the writes packets can take)
    if ctrlpkt.PACKETS:
        without, pm = ctrlpkt.split(cfg)
        if pm and ctrlpkt.worth(moved := ctrlpkt.Loader(pm)):
            cfg, loader = without, moved
    rest, left = prune(cfg, loader.ports() if loader is not None else ())
    packets = []
    if loader is not None:
        pre, _, at = loader.prelude(left + loader.slots(rest))
        rest = np.concatenate([pre, rest])
        packets = [(4 + w, p) for w, p in at]
    return _Configuration(np.concatenate([np.zeros(4, np.uint32), rest]), 1 + len(txn.op_offsets(rest)), packets,
                          quiet.ports(rest), quiet.quiet(without, moved) if moved is not None else None,
                          b"".join([rest.tobytes(), *(p.tobytes() for _, p in packets)]))


def _cut(code: np.ndarray, bds: Sequence[ShimBd], slots: Sequence[Slot]
         ) -> tuple[np.ndarray, np.ndarray, list[Block], list[np.ndarray]]:
    """A library ELF's control program (patched, 32-bit words) -> its header, its preamble (the operations before the
    first PDI load: the scratchpad's creation), one ``Block`` per entry and the two PDI loads its configurations
    alternate between; the load that the builder appends to a program of an odd number of configurations (so that it
    ends on the PDI opposite its first, which the next dispatch's first load must not skip) left out. ``bds``: its data
    BDs, ``slots``: where the ELF placed each entry's arguments. Its DDR patches go, and the no-ops XRT's form puts in
    their place (``txn.without_ddr_patches``): the ELF makes each patch a relocation of the BD before it, which the host
    resolves and the firmware skips (0.018 us each, as 12 no-ops on XRT 0.35 us). The RunOps' parameter syncs into the
    cores become host writes (``bdelide.host_params``), and their periodic regions are written out (``repeat.unroll``)."""
    keep = np.ones(len(code), bool)
    for p, op in txn.op_offsets(code[4:]):
        if op in (txn.OP_DDR_PATCH, txn.OP_NOOP):
            keep[4 + p:4 + p + (int(code[5 + p]) // 4 if op == txn.OP_DDR_PATCH else 1)] = False
    moved = np.cumsum(keep) - 1  # (each kept word's index after)
    code = code[keep]
    ops = [(p + 4, op) for p, op in txn.op_offsets(code[4:])]
    starts = [p for p, _ in ops] + [len(code)]
    loads = [i for i, (_, op) in enumerate(ops) if op == txn.OP_LOAD_PDI] + [len(ops)]

    def enables(a: int, b: int) -> list[int]:
        """The operations of ops[a:b] that enable a core."""
        return [i for i in range(a, b) if ops[i][1] == txn.OP_MASKWRITE
                and code[starts[i] + 2] & 0xFFFFF == _CORE_CONTROL and code[starts[i] + 4] & 1]

    if len(loads) > 2 and not enables(loads[-2], loads[-1]):  # (the builder's parity load: docstring)
        cut = loads[-2]
        ops, starts = ops[:cut], starts[:cut + 1]
        loads[-2:] = [cut]
    assert all(op == txn.OP_CREATE_SCRATCHPAD for _, op in ops[:loads[0]]), "operations before the first PDI load"
    by_entry: dict[int, list[int]] = {}  # entry -> its slots' indices by start (entries' slots overlap)
    for i in sorted(range(len(slots)), key=lambda i: slots[i][0]):
        by_entry.setdefault(slots[i][2], []).append(i)
    slot_starts = np.array([s[0] for s in slots], np.int64)
    bd_at = moved[np.array([bd.offset // 4 + 1 for bd in bds], np.int64)]  # (the address word)
    bd_start = np.array([bd.start for bd in bds], np.int64)
    made: dict[bytes, _Configuration] = {}  # an entry's configuration in ``code`` (after its PDI load) -> its Block's
    designs: dict[bytes, int] = {}  # ``_Configuration.key`` -> the first entry with it
    blocks: list[Block] = []
    for e, (a, b) in enumerate(itertools.pairwise(loads)):
        enabled = enables(a, b)
        assert enabled, f"block {e}: no core enables"
        r = enabled[-1] + 1  # (the RunOp: after the configuration's core enables)
        lo, mid, hi = starts[a], starts[r], starts[b]
        assert not ((bd_at >= lo) & (bd_at < mid)).any(), f"block {e}: a data BD in the configuration"
        sel = (bd_at >= mid) & (bd_at < hi)
        order = np.array(by_entry.get(e, []), np.int64)
        k = order[np.searchsorted(slot_starts[order], bd_start[sel], side="right") - 1] if sel.any() else order[:0]
        assert (bd_start[sel] >= slot_starts[k]).all() and (bd_start[sel] < [slots[i][1] for i in k]).all(), \
            f"block {e}: BD arguments"
        if (c := made.get(key := code[lo + 4:mid].tobytes())) is None:
            c = made[key] = _configuration(code[lo + 4:mid])
        run = host_params(Run(code[mid:hi].copy(), b - r, bd_at[sel] - mid))
        bd_arg, bd_rel = np.array([slots[i][3] for i in k], np.int64), bd_start[sel] - slot_starts[k]
        run, bd_arg, bd_rel = repeat.unroll(run, bd_arg, bd_rel)
        if (regions := repeat.find(run, bd_arg, bd_rel)) is not None:
            run, bd_arg, bd_rel = repeat.expand(regions, 0, np.zeros(1 + int(bd_arg.max(initial=0)), np.int64))
        blocks.append(Block(c.config, c.n_config, run, bd_arg, bd_rel, designs.setdefault(c.key, e), c.packets, c.ports,
                            c.quiet, e, regions))
    loadpdi = {tuple(code[starts[i]:starts[i] + 4].tolist()) for i in loads[:-1]}
    assert len(loadpdi) == 2, f"configurations alternate between two PDI loads: {len(loadpdi)}"
    return code[:4].copy(), code[4:starts[loads[0]]].copy(), blocks, [np.array(v, np.uint32) for v in sorted(loadpdi)]


class Assembler:
    """Programs of a library ELF's blocks (``_cut``)."""

    def __init__(self, code: np.ndarray, bds: Sequence[ShimBd], slots: Sequence[Slot], census: Census | None = None):
        """``census``: the library's cores' acquires of a neighbour's lock (``neighbour_locks.census``; None: every
        configuration with the array reset)."""
        self.header, self.preamble, self.blocks, self.loadpdi = _cut(code, bds, slots)
        # (the PDI load of the next configuration with the reset, the other most likely the firmware's last; the first:
        # the second, as the control program starts)
        self.parity = 1
        self.item_ops: list[int] = []  # (the last ``assemble``'s operation count through the end of each of its items)
        self.params = np.zeros((0, 2), np.int64)  # (the last ``assemble``'s core parameter words: ``assemble``)
        self.reuse = ctrlpkt.PACKETS and census is not None  # (configurations without the array reset: ``Quiet``)
        # (per design: its cores that acquire a neighbour's lock, and those (tile, lock); the census has them under one
        # of the design's entries, the one whose device the others share)
        self._neighbours: dict[int, tuple[frozenset[tuple[int, int]], frozenset[tuple[tuple[int, int], int]]]] = {}
        for e, v in (census or {}).items():
            cores, held = self._neighbours.get(d := self.blocks[e].design, (frozenset(), frozenset()))
            self._neighbours[d] = (cores | {t for t, _, _ in v}, held | {(lt, k) for _, lt, k in v})
        # (the designs with a memory tile DMA on a neighbour's lock: in the configuration, or in the RunOp of any of its
        # entries, which run one after another on it)
        self._far = {b.design for b in self.blocks if b.quiet is not None and (b.quiet.far or quiet.far({}, b.run))}
        self._pre: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
        self._variants: dict[tuple[int, int], int] = {}  # ((entry, copies) -> its block: ``variant``)
        self._lock = threading.Lock()
        self._offsets: dict[bytes, int] = {}  # (each distinct packet stream's byte offset in the packet buffer)
        self.packet_bytes = 0
        # (each distinct configuration, with the array reset and without, and its packets)
        self._distinct = list({id(c.config): (c.config, c.packets) for b in self.blocks for c in (b, b.quiet)
                               if c is not None}.values())
        for _, packets in self._distinct:
            for _, p in packets:
                if (key := p.tobytes()) not in self._offsets:
                    self._offsets[key] = self.packet_bytes
                    self.packet_bytes += len(key)
        self._parsed: dict[tuple[int, bool], trim.Parsed] = {}  # ((entry, with the reset) -> its configuration's)
        self._entries = len(self.blocks)  # (the runlist's; ``variant`` appends)
        self._run_writes: dict[int, np.ndarray] = {}  # (per design: ``_voided``)
        self._after: dict[tuple[int, bool], np.ndarray] = {}
        self._trimmed: dict[tuple[tuple[int, bool] | None, int], tuple[np.ndarray, int]] = {}
        self._address(0)  # (until ``place``: the packets' offsets, so that distinct packet BDs differ)

    def variant(self, e: int, n: int, strides: np.ndarray) -> int:
        """The block of entry ``e`` with each repeat region n times (``repeat.expand``; ``strides``: bytes per copy, per
        argument slot), added once per (e, n); returns its index (an item's entry). Its design is the entry's."""
        with self._lock:
            if (e, n) not in self._variants:
                blk = self.blocks[e]
                if blk.regions is None:
                    raise ValueError(f"entry {e}: no repeat region")
                run, arg, rel = repeat.expand(blk.regions, n, strides)
                self.blocks.append(dataclasses.replace(blk, run=run, bd_arg=arg, bd_rel=rel))
                self._variants[(e, n)] = len(self.blocks) - 1
            return self._variants[(e, n)]

    def place(self, view: np.ndarray, address: int) -> None:
        """Write the configurations' control packets into the packet buffer (``view``: its uint32 words, at the device
        address ``address``) and their shim BDs' addresses into the configurations."""
        for data, off in self._offsets.items():
            view[off // 4:off // 4 + len(data) // 4] = np.frombuffer(data, np.uint32)
        self._address(address)

    def _address(self, address: int) -> None:
        """Write the packets' shim BD addresses (the packet buffer at ``address``) into the configurations; the trimmed
        ones (``_trim``: copies) are made again."""
        for cfg, packets in self._distinct:
            for w, p in packets:
                a = address + self._offsets[p.tobytes()]
                cfg[w], cfg[w + 1] = a & 0xFFFFFFFF, a >> 32
        self._parsed.clear()
        self._after.clear()
        self._trimmed.clear()

    def _config(self, e: int, reset: bool) -> tuple[np.ndarray, trim.Parsed]:
        """Entry ``e``'s configuration with the array reset or its ``Quiet``, and ``trim.parse`` of it."""
        blk = self.blocks[e]
        cfg = blk.config if reset else blk.quiet.config
        if (parsed := self._parsed.get((blk.entry, reset))) is None:
            parsed = self._parsed[(blk.entry, reset)] = trim.parse(cfg)
        return cfg, parsed

    def _voided(self, design: int) -> np.ndarray:
        """The tracked registers (``trim``) a design's RunOps leave unknown: those they write, every one where a
        TileControl master port is enabled while they run (by the design's configuration or by a RunOp: control
        packets write registers then, ``trim.controls``)."""
        if (out := self._run_writes.get(design)) is None:
            es = [e for e, b in enumerate(self.blocks[:self._entries]) if b.design == design]
            runs = [self.blocks[e].regions.run if self.blocks[e].regions is not None else self.blocks[e].run
                    for e in es]
            if any(trim.controls(r.words, ops=r.ops) for r in runs) or \
                    trim.controls(runs[0].words[:0], trim.left(*self._config(es[0], True), trim.unknown())):
                out = np.arange(trim.N_REGS)
            else:
                out = np.unique(np.concatenate([trim.writes(r.words, r.ops) for r in runs]))
            self._run_writes[design] = out
        return out

    def _known(self, conf: tuple[int, bool]) -> np.ndarray:
        """What the tracked registers (``trim``) hold after the configuration ``conf`` (its entry, whether the one with
        the array reset) and its design's RunOps."""
        if (known := self._after.get(conf)) is None:
            e, reset = conf
            left = trim.left(*self._config(e, reset), trim.reset() if reset else trim.unknown())
            known = self._after[conf] = trim.without(left, self._voided(self.blocks[e].design))
        return known

    def _trim(self, conf: tuple[int, bool] | None, e: int) -> tuple[np.ndarray, int]:
        """Entry ``e``'s configuration without the writes of values its registers hold (``trim``; its words and
        operation count): after the configuration ``conf`` (``_known``), its ``Quiet``; None: the one with the array
        reset."""
        if (out := self._trimmed.get((conf, e))) is None:
            known = trim.reset() if conf is None else self._known(conf)
            out = self._trimmed[(conf, e)] = trim.trim(*self._config(e, conf is None), known)
        return out

    def _configure(self, e: int, prev: int | None) -> bool:
        """Whether item ``e`` after item ``prev`` takes its design's configuration."""
        return prev is None or self.blocks[prev].design != self.blocks[e].design

    def _before(self, p: int, e: int) -> tuple[np.ndarray, int]:
        """The transaction before entry ``e``'s ``Quiet`` after entry ``p``'s (words, operation count): ``p``'s cores
        outside ``e``'s tiles held in reset, and its cores that acquire a neighbour's lock (and those locks' tiles'),
        then each of those locks written ``ctrlpkt.LOCK_FLUSH`` (granting the acquire such a core left pending: neither
        its reset cancels it nor, when the lock's tile comes first, that tile's own quiescing) and 0."""
        if (p, e) not in self._pre:
            qp, qe = self.blocks[p].quiet, self.blocks[e].quiet
            crossers, locks = self._neighbours.get(self.blocks[p].design, ((), ()))
            stop = (qp.cores - qe.tiles) | set(crossers) | {t for t, _ in locks if t in qp.cores}
            t = txn.Txn()
            for c, r in sorted(stop):
                t.write32(txn.tile_address(c, r, _CORE_CONTROL), CORE_CONTROL_RESET)
            for (c, r), k in sorted(locks):
                for v in (ctrlpkt.LOCK_FLUSH, 0):
                    t.write32(txn.tile_address(c, r, ctrlpkt.LOCKS[2][0] + 16 * k), v)
            self._pre[(p, e)] = (t.words()[4:], t.n_ops)
        return self._pre[(p, e)]

    def _quiet(self, p: int | None, e: int, ports: dict[int, dict[int, int]]) -> bool:
        """Whether entry ``e``'s configuration after entry ``p``'s goes without the array reset (``ports``: the stream
        switch port configurations since the last reset): not where ``p`` leaves an acquire pending that no flush
        reaches (a memory tile DMA's on a neighbour's lock, a core's on a neighbour's lock its tile's DMA also takes),
        where a memory tile DMA of ``e`` takes a neighbour's lock (it can start before that tile's column is quiesced,
        and the flush's value would grant its acquire), where a channel of ``e`` sends before any lock release (the
        previous routes would take it), or where a master port enabled since the last reset that ``e`` does not
        configure would take a stream of ``e`` (its slave enabled) or packets (in packet mode)."""
        if not self.reuse or p is None or self.blocks[p].quiet is None or self.blocks[e].quiet is None:
            return False
        qp, qe = self.blocks[p].quiet, self.blocks[e].quiet
        _, locks = self._neighbours.get(self.blocks[p].design, ((), ()))
        if self._far & {self.blocks[p].design, self.blocks[e].design} or qe.early or \
                any(k in qp.dma_locks.get(t, ()) for t, k in locks):
            return False
        for tile, regs in qe.ports.items():
            old = ports.get(tile)
            if not old:
                continue
            (m0, m1), (s0, _) = tile_map(txn.address_row(tile)).ports
            for reg, v in old.items():
                if m0 <= reg < m1 and v >> 31 and reg not in regs and \
                        (v >> 30 & 1 or regs.get(s0 + 4 * (v & 0x7F), old.get(s0 + 4 * (v & 0x7F), 0)) >> 31):
                    return False
        return True

    def assemble(self, items: Sequence[Item]) -> np.ndarray:
        """A control program (a TXN) of the items; advances ``parity``; ``item_ops`` holds where each item ends,
        ``params`` the word of each core parameter value the host writes and its scratchpad slot (``bdelide.Run``)."""
        parts, n_ops, prev = [self.header, self.preamble], len(self.preamble) // 4, None  # (CREATE_SCRATCHPAD: 4 words)
        self.item_ops = ends = []
        size, params = self.header.size + self.preamble.size, []
        state = np.full((64, _MEM_BD_WORDS), -1, np.int64)  # (per column: the BDs held)
        ports: dict[int, dict[int, int]] = {}  # (the port configurations since the last array reset, per tile)
        conf: tuple[int, bool] | None = None  # (the last configuration's entry, whether with the reset: ``_trim``)
        ids: set[tuple[int, int, int]] = set()  # (the shim channels' controller ids since the last array reset)
        for e, addrs in items:
            blk = self.blocks[e]
            configure = self._configure(e, prev)
            if configure and self._quiet(prev, e, ports):
                pre, n_pre = self._before(prev, e)
                cfg, n_cfg = self._trim(conf, e)
                parts += [self.loadpdi[self.parity ^ 1], pre, cfg[4:]]  # (the PDI loaded last: skipped)
                size += parts[-3].size + pre.size + parts[-1].size
                n_ops += n_cfg + n_pre
                for tile, regs in blk.quiet.ports.items():
                    ports.setdefault(tile, {}).update(regs)
                state[:] = -1
                conf = (e, False)
            elif configure:
                cfg, n_cfg = self._trim(None, e)
                cfg = cfg.copy()
                cfg[:4] = self.loadpdi[self.parity]
                if prev is None:  # (a piece's first: the other PDI loaded first, so that this load is never skipped)
                    parts.append(self.loadpdi[self.parity ^ 1])
                    size += parts[-1].size
                    n_ops += 1
                self.parity ^= 1
                parts.append(cfg)
                size += cfg.size
                n_ops += n_cfg
                ports = {tile: dict(regs) for tile, regs in blk.ports.items()}
                state[:] = -1
                conf = (e, True)
                ids.clear()
            run = blk.run if configure else blk.run.again(self.blocks[prev].run)
            written, bare = run.controller_ids
            if written <= ids:
                run = bare
            ids |= written
            run = run.emit(state)
            words, bd_words = run.words.copy(), run.bd_words
            addr = np.asarray(addrs, np.int64)[blk.bd_arg] + blk.bd_rel
            if addr.size and (addr.min() < 0 or addr.max() >= 1 << 48):
                raise txn.HardwareLimitError(f"item {len(ends)} (entry {e}): BD addresses {int(addr.min()):#x} .. "
                                             f"{int(addr.max()):#x} do not fit a BD's 48 bits")
            words[bd_words] = (addr & 0xFFFFFFFC).astype(np.uint32)
            words[bd_words + 1] = (words[bd_words + 1] & 0xFFFF0000) | (addr >> 32).astype(np.uint32)
            parts.append(words)
            params.append(run.params + [size, 0])
            size += words.size
            n_ops += run.n_ops
            ends.append(n_ops)
            prev = e
        out = np.concatenate(parts)
        out[2], out[3] = n_ops, 4 * out.size
        self.params = np.concatenate(params) if params else np.zeros((0, 2), np.int64)
        return out

    def bounds(self, items: Sequence[Item], splits: Collection[int], limit: int = PIECE_BYTES) -> list[int]:
        """The item bounds of a program's pieces: ``splits``, and a cut at the last change of design before a piece
        would exceed ``limit`` bytes."""
        def nbytes(i: int, prev: int | None) -> int:  # (as ``assemble`` emits it, all memory-tile BDs written)
            e = items[i][0]
            blk = self.blocks[e]
            if prev is None:  # (two PDI loads, then the configuration)
                return 4 * (4 + blk.config.size + blk.run.words.size)
            if self._configure(e, prev):
                quiet = blk.quiet.config.size + self._before(prev, e)[0].size \
                    if self.reuse and blk.quiet is not None and self.blocks[prev].quiet else 0
                return 4 * (max(blk.config.size, quiet) + blk.run.words.size)
            return 4 * blk.run.again(self.blocks[prev].run).words.size

        empty = 4 * (4 + self.preamble.size)
        forced = set(splits) | {len(items)}
        bounds, size, prev, last_change = [0], empty, None, 0
        for i, (e, _) in enumerate(items):
            if i in forced and i:
                bounds.append(i)
                size, prev = empty, None
            n = nbytes(i, prev)
            if prev is None or self.blocks[e].design != self.blocks[prev].design:
                last_change = i
            if size + n > limit and i > bounds[-1]:
                cut = last_change if last_change > bounds[-1] else i
                bounds.append(cut)
                size, prev = empty, None
                for j in range(cut, i + 1):  # (the items moved into the new piece)
                    size += nbytes(j, prev)
                    prev = items[j][0]
                continue
            size += n
            prev = e
        bounds.append(len(items))
        return sorted(set(bounds))

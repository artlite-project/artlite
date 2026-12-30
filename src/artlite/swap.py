"""Overlay designs that take turns in one hardware context: a model's and its block drafter's
(``overlay.OverlayDevice``'s ``beside``). Between contexts the firmware loads the next one's PDI and the design's code
pages follow by its prologue (Qwen4 with DFlash2: ~5 ms a round); in one context a transaction (``Swap``) puts a design
in place of the one the array holds, as a library's program changes designs without the array reset
(``operators.fused.quiet``): every tile quiesced, then configured, by control packets, in 0.1 to 0.2 ms.

A swap holds from every state of the context: any of its designs waiting for a dispatch, the same one too, or the
context's PDI just loaded (another context ran, the NPU slept, a dispatch failed). It holds every core in reset before
the first packet: a core's acquire of a neighbour's lock (its kernels' too) outlives the core's reset, and the flush of the
lock's tile grants it, to a core that runs on if its own tile's packets come later. The tiles that only another design
uses are quiesced with the design's own. The code pages' state (their stores, the BDs that send them, the cores' state
words) goes into the packets: a memory tile's bytes are the design's that the array holds."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from . import txn
from .array import config, pdi
from .array.ops import transaction
from .build_dir import Build
from .npu_regs import CORE_CONTROL_RESET, CORE_TILE
from .operators.fused import ctrlpkt, quiet

_FIRST_LOCK = {row: locks for row, (locks, _) in ctrlpkt.LOCKS.items()}


@dataclass(frozen=True, eq=False)
class Design:
    """A design's configuration: the operations that stay in the transaction (``rest``), the writes that packets take
    per tile (``ctrlpkt.split``), and whether it can take turns with others (``turns``)."""

    rest: np.ndarray
    writes: ctrlpkt.Writes
    turns: bool

    @staticmethod
    def of(build: Build) -> Design:
        """An operator's compiled design. It takes turns unless a channel of it sends before any lock release (the ports
        of the design before may still stand) or a memory tile's DMA takes a neighbour's lock (``quiet.Quiet``)."""
        ops = config.merged(pdi.decode_cdo(pdi.pdi_cdo(build.pdi())))
        rest, writes = ctrlpkt.split(transaction(ops)[4:])
        values = {tile: quiet.values(w, tile[1]) for tile, w in writes.items()}
        return Design(rest, writes, not quiet.early(values) and not quiet.far(values))


@dataclass(frozen=True, eq=False)
class Swap:
    """The transaction that puts a design on the array (``words``) and the packets it streams from a host buffer of
    ``nbytes`` (``place``)."""

    words: np.ndarray
    packets: list[tuple[int, np.ndarray]]  # (the word of a shim BD's address, its packets)
    offsets: dict[bytes, int]  # (each distinct stream of packets -> its byte in the buffer: columns' are often the same)
    nbytes: int

    def place(self, view: np.ndarray, address: int) -> np.ndarray:
        """Write the packets into the buffer (``view``: its bytes, at the device's ``address``); returns the
        transaction."""
        for stream, at in self.offsets.items():
            view[at:at + len(stream)] = np.frombuffer(stream, np.uint8)
        words = self.words.copy()
        for w, p in self.packets:
            a = address + self.offsets[p.tobytes()]
            words[w], words[w + 1] = a & 0xFFFFFFFF, a >> 32
        return words


def swap(new: Design, designs: Collection[Design], pages: np.ndarray | None = None) -> Swap:
    """The swap to ``new`` in the context where ``designs`` take turns; ``pages``: the transaction that brings its code
    pages' state (``OverlayDevice.set_prologue``)."""
    writes = {tile: list(w) for tile, w in new.writes.items()}
    for tile in {t for d in designs for t in d.writes} - writes.keys():
        # (quiesced alone: a tile's quiescing packets go before writes of it)
        writes[tile] = [(_FIRST_LOCK[min(tile[1], 2)], np.zeros(1, np.uint32))]
    if pages is not None:
        _add(pages[4:], writes)
    form = quiet.quiet(new.rest, ctrlpkt.Loader(writes))
    t = txn.Txn()
    for c, r in sorted(form.cores):
        t.write32(txn.tile_address(c, r, CORE_TILE.control[0]), CORE_CONTROL_RESET)
    before = t.words()
    words = np.concatenate([before, form.config[4:]])
    words[2], words[3] = t.n_ops + form.n_config - 1, words.nbytes  # (``n_config`` counts a PDI load)
    offsets: dict[bytes, int] = {}
    nbytes = 0
    for _, p in form.packets:
        if (stream := p.tobytes()) not in offsets:
            offsets[stream], nbytes = nbytes, nbytes + p.nbytes
    return Swap(words, [(before.size - 4 + w, p) for w, p in form.packets], offsets, nbytes)


def _add(words: np.ndarray, writes: ctrlpkt.Writes) -> None:
    """The writes of a transaction (its operations) at the end of their tiles' packets."""
    ops = txn.op_offsets(words)
    for (p, op), end in zip(ops, [*(q for q, _ in ops[1:]), len(words)], strict=True):
        if op not in (txn.OP_WRITE, txn.OP_BLOCKWRITE):
            raise NotImplementedError(f"operation {op:#x} in control packets")
        reg = int(words[p + 2])
        writes.setdefault((reg >> 25, reg >> 20 & 0x1F), []).append(
            (reg & 0xFFFFF, words[p + 4:end] if op == txn.OP_BLOCKWRITE else words[p + 4:p + 5]))

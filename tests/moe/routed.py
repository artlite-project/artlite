"""An expert pool and its steps' mailbox (``artlite.moe.pool``, ``artlite.moe.mailbox``) without the NPU: a pool whose packs
are recorded (``Recorded``), a stand-in device whose ACT holds the MoE layers' routing objects, written as the columns'
helper cores write them (``Routed``)."""

import os
from types import SimpleNamespace
from unittest import mock

import numpy as np

from artlite.decode import route as MR
from artlite.decode.protocol import M_NITEM, XB, items_at
from artlite.gguf_model import GGUFFile
from artlite.moe import mailbox
from artlite.moe.pool import ExpertPool
from artlite.moe.steps import cp_bytes
from artlite.operators.design import COLS

from ..decode import route_ref

STRIDE = 4096  # (a half's bytes)
BASE = 0x1_2340_0000  # (the image's device address: above 4 GB, the BDs' high words used)
ACT = 0x8000_5000_0000  # (ACT's)

Items = list[list[tuple[int, int, int]]]  # (per column its items: an expert, its first and its last half)


def held(pool: ExpertPool, L: int) -> dict[int, int]:
    """Layer L's resident experts: their slots, each slot's expert that one."""
    g, row = pool.row[L]
    at = {e: int(s) for e, s in enumerate(pool.slot[L]) if s >= 0}
    assert all(g.expert[s] == row * pool.E + e for e, s in at.items())
    return at


class Recorded(ExpertPool):
    """A pool of a stand-in image (``layers`` of E experts, C slots each, the ring of two layers' E - C runs after them;
    ``large``: those whose experts take twice the bytes) whose packs and copies are recorded, not made (its stand-in file
    has no tensors: no direct reads)."""

    def __init__(self, *, C: int, E: int, layers: tuple[int, ...] = (0, 3), large: tuple[int, ...] = ()):
        slabs, end = [], 0
        for L in layers:
            n = STRIDE * (1 + (L in large))
            slabs.append(SimpleNamespace(layer=L, cols=2 * E, offset=end, col_stride=n,
                                         blocks=[SimpleNamespace(tensors=(f"blk.{L}.ffn_gate_up_exps.weight",))]))
            end += 2 * C * n
        image = SimpleNamespace(pool=C, slabs=slabs, staging=2 * (E - C), staging_at=end,
                                run_bytes=2 * max(r.col_stride for r in slabs))
        with mock.patch.dict(os.environ, {"ARTLITE_DIRECT_IO": "0"}):
            super().__init__(image, GGUFFile.__new__(GGUFFile), np.zeros(0, np.uint8), BASE)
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


class Routed:
    """``pool``'s mailbox for a design of ``slots`` (8: two chains) on a stand-in device: ``dev.submit`` writes every
    layer's routing (``step``: per layer its items) at once, as an array that ran ahead."""

    def __init__(self, pool: ExpertPool, *, slots: int = 4):
        self.chains = 2 if slots == 8 else 1
        self.pool, self.slots, self.pitch = pool, slots, cp_bytes(self.chains) + XB
        n = len(pool.layers)
        self.cp = {L: k * COLS * self.pitch for k, L in enumerate(pool.layers)}
        self.at = n * COLS * self.pitch
        self.act = np.zeros(self.at + mailbox.nbytes(n), np.uint8)
        self.step: dict[int, Items] = {}
        self.runs = self.waits = 0
        self.dev = SimpleNamespace(
            op=SimpleNamespace(BD_BASE={"X": 4, "C": 8}), stale=False, view=lambda name: self.act,
            address=lambda name, offset: ACT + offset, flush=lambda name, offset, nbytes: None,
            submit=self._submit, wait=self._wait)
        self.mailbox = mailbox.Mailbox(pool, self.dev, self.cp, pitch=self.pitch, slots=slots, chains=self.chains,
                                       at=self.at)

    def _submit(self, transaction: object) -> None:
        self.runs += 1
        for L, items in self.step.items():
            self.write(L, items)

    def _wait(self) -> None:
        self.waits += 1

    def words(self, L: int, c: int) -> np.ndarray:
        """Column c's routing objects of layer L (uint32)."""
        at = (self.cp[L] + c * self.pitch) // 4
        return self.act.view(np.uint32)[at:at + self.pitch // 4]

    def says(self, L: int) -> int:
        """What layer L's line says: the BD it pushes."""
        return int(self.act[self.at + mailbox.LINE * self.pool.layers.index(L):].view(np.uint32)[2])

    def packets(self, L: int, items: Items) -> list[np.ndarray]:
        """The columns' control packets (``route_ref.packet_words``) for layer L's items at the runs of the layer's own
        slots that stand in their place of the experts."""
        base = self.pool.base + self.pool.first[L].offset
        return [route_ref.packet_words(c, base=base, stride=self.pool.stride(L), a_packet=3, chains=self.chains)
                for c in items]

    def write(self, L: int, items: Items) -> None:
        """Layer L's routing in ACT: the packets (every address slot 0's: ``M_RSTEP`` 0), then each column's items."""
        meta = MR.rbuf_meta(self.chains)
        first = meta + items_at(self.chains)
        for c, p in enumerate(self.packets(L, [[(0, h0, h1) for _, h0, h1 in col] for col in items])):
            w = self.words(L, c)
            w[:cp_bytes(self.chains) // 4] = 0  # (whole objects)
            w[:len(p)] = p
            for i, (e, h0, h1) in enumerate(items[c]):
                w[first + MR.item_words(self.slots) * i] = e | h0 << 8 | h1 << 9
            w[meta + M_NITEM] = len(items[c])

    def serve(self, L: int, experts: list[int]) -> list[int]:
        """The slots of ``experts`` after a step that routes to them in layer L alone."""
        self.mailbox.box.begin(1)
        self.write(L, [[(e, 0, 1) for e in experts[c::COLS] or [experts[c % len(experts)]]] for c in range(COLS)])
        assert self.mailbox._answer(self.pool.layers.index(L), L)
        return [int(self.pool.slot[L][e]) for e in experts]

"""A host that is late once in every decode step on an expert pool (``artlite.moe.mailbox``), on the NPU: each step runs
again, from inputs and a state that its first run changed."""

import time

import pytest

from artlite.decode import route as MR
from artlite.decode.protocol import M_NITEM
from artlite.moe import mailbox


class Late:
    """The host's answers of ``ov``'s steps (a model's overlay or a drafter's, loaded), late at one layer in the first run
    of each step after an ``arm`` (the layers in turn): by turns past the end of the lists and only past the bound.
    ``late``: the late answers; ``expired``: those before which the array was seen at the next layer."""

    OUTER = 256  # (1/64 of the outer list: a wait of ~10 ms)

    @classmethod
    def shorten(cls, mp: pytest.MonkeyPatch) -> None:
        """The waits' lists and bound of the overlays that load from here on."""
        mp.setattr(mailbox, "BOUND_US", mailbox.BOUND_US * cls.OUTER // mailbox.OUTER)
        mp.setattr(mailbox, "OUTER", cls.OUTER)

    def __init__(self, ov: object):
        self.ov, self.layers, self.answer = ov, ov.mailbox.layers, ov.mailbox._answer
        self.step = self.late = self.expired = 0
        self.at: int | None = None
        ov.mailbox._answer = self

    def arm(self) -> None:
        """The next step's host is late."""
        self.at, self.step = self.step % len(self.layers), self.step + 1

    def count(self, L: int) -> int:
        """Column 0's item count of layer L's routing (0xFFFFFFFF before it is written), checked: every packet's address
        slot 0's (``M_RSTEP`` 0)."""
        ov, at, meta = self.ov, self.ov.cp[L], MR.rbuf_meta(self.ov.moe_steps.chains)
        ov.dev.fetch("ACT", at, 4 * (meta + 64))
        w = ov.dev.view("ACT")[at:].view("u4")
        n = int(w[meta + M_NITEM])
        if n <= MR.MAX_ITEMS:
            base = ov.expert_pool.base + ov.expert_pool.first[L].offset
            addr = [int(w[a]) | (int(w[a + 1]) & 0xFFFF) << 32 for a in map(MR.address_word, range(n))]
            assert all(a - base in (0, ov.expert_pool.stride(L)) for a in addr), (L, addr, base)
        return n

    def __call__(self, k: int, L: int) -> bool:
        if self.at == k:
            self.at = None
            self.late += 1
            lists = mailbox.INNER * mailbox.OUTER * 0.58e-6  # (s, at least: ``mailbox.BOUND_US``)
            past = self.step // len(self.layers) % 2
            time.sleep(2.5 * lists if past else 0.8 * lists)
            assert self.count(L) != 0xFFFFFFFF
            if past and k + 1 < len(self.layers):
                self.expired += self.count(self.layers[k + 1]) != 0xFFFFFFFF
        return self.answer(k, L)

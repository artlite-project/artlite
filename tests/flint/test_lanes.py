"""Flint's lanes on the NPU (``NpuFlint(sequences=)``; models/lanes.py): three conversations on one model object, each
on a separate thread, against each one alone: greedy replies token for token, without drafts and with the DFlash2
drafter's (one drafter whose records hold one lane's sequence at a time: ``models.dflash``' ``own``; a lane's rows of
the shared steps injected from the staging region), the lanes' decode rounds in joint steps; after the rounds the
lanes shared, each lane's drafter gives the block (bf16 bits of its logits) it gives after the conversation alone."""

import numpy as np
import pytest

from artlite.model_config import flint_gguf
from models import open_model
from models.flint.flint import NpuFlint
from models.npu_model import NpuModel

from ..lane_checks import alone, chats, reply, together
from ..model_files import require

pytestmark = pytest.mark.slow  # the whole model on the NPU: run with --run-slow

N = 64  # a reply's tokens


def test_lanes_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    # (a block in every round that has a slot for a draft: the drafter's records change lanes between them)
    monkeypatch.setattr(NpuFlint, "_block_pays", lambda self, k: True)
    path = flint_gguf()
    require(path)
    model = open_model(path)
    npu = model.load(capacity=4096, sequences=3)
    assert len(npu.lanes) == 3 and "3 sequences" in npu.describe() and npu.dflash is not None
    assert all(lane.flash is not None and lane.flash.model is lane for lane in npu.lanes)
    prompts = chats(model)

    def probe(lane: NpuModel, token: int) -> np.ndarray:
        """The drafter's block after the token (the next position's), the lane's rows that wait injected: its logits'
        bits."""
        with lane.device():
            fd, d = lane.flash, npu.dflash
            assert not fd.lost
            fd.own()
            fd._run(np.stack([lane._embed([token])[0], *[lane._mask] * (d.cfg.block - 1)]), lane.position)
            return d.logits().view(np.uint16).copy()

    def counters() -> tuple[int, int, int]:
        return npu._total("blocks"), npu._total("drafted") - npu._total("drafted_ctx"), \
            npu._total("accepted") - npu._total("accepted_ctx")

    for drafts in (0, 3):
        want = alone(npu, prompts, N, drafts=drafts)
        c0 = counters()
        blocks = []  # (again: the head's table has seen every reply by now)
        for ids, w in zip(prompts, want, strict=True):
            assert reply(npu, ids, N, drafts=drafts) == w
            blocks.append(probe(npu, w[-1]))
        c1 = counters()
        _, by = together(npu, prompts, want, N, drafts=drafts, wait=0.5)
        c2 = counters()
        print(f"blocks, their drafts, kept: alone {tuple(b - a for a, b in zip(c0, c1, strict=True))}, together "
              f"{tuple(b - a for a, b in zip(c1, c2, strict=True))}")
        # (a lane's prompt takes as long as some twenty of the others' rounds, which run between its chunk's pieces;
        # with drafts the lanes that copy are through before the third's prompt)
        assert by[1] + by[2] >= (6 if drafts else 30) and (drafts or by[2] >= 15), by
        if drafts:  # (the drafter drafted in both, and its guesses were kept)
            assert c1[0] > c0[0] and c2[0] > c1[0] and c2[2] - c1[2] > 0.25 * (c2[1] - c1[1]), (c0, c1, c2)
        for s, lane in enumerate(npu.lanes):  # (each lane's records and the rows that wait: the conversation's alone)
            assert np.array_equal(probe(lane, want[s][-1]), blocks[s]), f"{drafts} drafts: lane {s}'s drafter after the shared rounds"
